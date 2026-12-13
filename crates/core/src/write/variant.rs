/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
//! Variant handling at the Arrow input and Parquet output boundaries.

use crate::error::{CoreError, Result};
use crate::schema::variant::contains_variant;
use arrow_array::{ArrayRef, RecordBatch, cast::AsArray};
use arrow_schema::{DataType, Field, FieldRef, Schema};
use parquet::arrow::{ArrowSchemaConverter, arrow_writer::ArrowWriterOptions};
use parquet::basic::LogicalType;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::{SchemaDescriptor, Type, TypePtr};
use parquet::variant::{VariantArray, VariantType, shred_variant};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Physical encoding options for a native INSERT commit.
#[derive(Clone, Debug, Default)]
pub struct AppendOptions {
    /// Variant paths and their Parquet shredding targets. Use `event.payload` for
    /// a struct child and `items[]` for the elements of a list of Variants.
    /// Unlisted columns use the default unshredded encoding.
    pub variant_shredding: BTreeMap<String, DataType>,
}

// Accept only targets that the Arrow writer maps to a Parquet Variant shredded type.
// In particular, FixedSizeBinary(16) would lack the required UUID annotation.
fn validate_shredding_target(name: &str, target: &DataType) -> Result<()> {
    use arrow_schema::TimeUnit::{Microsecond, Nanosecond};
    match target {
        DataType::Struct(fields) if fields.is_empty() => Err(CoreError::Schema(format!(
            "Variant shredding target for '{name}' contains an empty struct"
        ))),
        DataType::Struct(fields) => fields
            .iter()
            .try_for_each(|f| validate_shredding_target(name, f.data_type())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _) => validate_shredding_target(name, f.data_type()),
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Time64(Microsecond)
        | DataType::Timestamp(Microsecond | Nanosecond, _)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => Ok(()),
        DataType::Decimal32(p @ 1..=arrow_schema::DECIMAL32_MAX_PRECISION, s)
        | DataType::Decimal64(p @ 1..=arrow_schema::DECIMAL64_MAX_PRECISION, s)
        | DataType::Decimal128(p @ 1..=arrow_schema::DECIMAL128_MAX_PRECISION, s)
            if u8::try_from(*s).is_ok_and(|scale| scale <= *p) =>
        {
            Ok(())
        }
        _ => Err(CoreError::Schema(format!(
            "unsupported Variant shredding target {target} for '{name}'"
        ))),
    }
}

/// Recover the writer's target from a Parquet Variant envelope. An object
/// wraps each child in its own (value, typed_value) pair, as do list elements.
fn shredding_type(envelope: &DataType) -> Option<DataType> {
    let DataType::Struct(fields) = envelope else {
        return None;
    };
    let (_, typed) = fields.find("typed_value")?;
    match typed.data_type() {
        DataType::Struct(children) => {
            let fields: Vec<_> = children
                .iter()
                .filter_map(|child| {
                    let ty = shredding_type(child.data_type())?;
                    Some(Field::new(child.name(), ty, true))
                })
                .collect();
            (!fields.is_empty()).then(|| DataType::Struct(fields.into()))
        }
        DataType::List(element) => {
            let ty = shredding_type(element.data_type())?;
            Some(DataType::List(Arc::new(Field::new(
                element.name(),
                ty,
                true,
            ))))
        }
        ty => Some(ty.clone()),
    }
}

/// Each file group can have a different physical layout. Follow only paths
/// that are still Variants in the logical schema being compacted.
pub(super) fn compaction_targets(
    logical: &Schema,
    physical: &Schema,
) -> BTreeMap<String, DataType> {
    fn collect(
        path: String,
        field: &Field,
        source: &Field,
        targets: &mut BTreeMap<String, DataType>,
    ) {
        if field.has_valid_extension_type::<VariantType>() {
            // A foreign writer can use a target we cannot write (e.g. UUID).
            // Keep those values in the logical encoding.
            if let Some(ty) = shredding_type(source.data_type())
                && validate_shredding_target(&path, &ty).is_ok()
            {
                targets.insert(path, ty);
            }
            return;
        }
        match (field.data_type(), source.data_type()) {
            (DataType::Struct(children), DataType::Struct(stored)) => {
                for child in children {
                    if let Some((_, physical)) = stored.find(child.name()) {
                        collect(format!("{path}.{}", child.name()), child, physical, targets);
                    }
                }
            }
            (DataType::List(child), DataType::List(physical)) => {
                collect(format!("{path}[]"), child, physical, targets);
            }
            _ => {}
        }
    }
    let mut targets = BTreeMap::new();
    for field in logical.fields() {
        if contains_variant(field)
            && let Ok(source) = physical.field_with_name(field.name())
        {
            collect(field.name().clone(), field, source, &mut targets);
        }
    }
    targets
}

// Hudi column names are Avro identifiers. A dot descends into a struct and
// [] applies the rest of the path to each list element, independent of the
// Arrow element field name.
fn split_field(path: &str) -> (&str, &str) {
    path.split_at(path.find(['.', '[']).unwrap_or(path.len()))
}

fn shred_at(
    field: &FieldRef,
    column: &ArrayRef,
    path: &str,
    target: &DataType,
) -> Result<(FieldRef, ArrayRef)> {
    use arrow_array::{Array, FixedSizeListArray, LargeListArray, ListArray, StructArray};

    let invalid = || CoreError::Schema(format!("cannot shred '{}' at '{path}'", field.name()));
    let array: ArrayRef = if path.is_empty() {
        field.try_extension_type::<VariantType>()?;
        let values = VariantArray::try_new(column.as_ref())?;
        Arc::new(shred_variant(&values, target)?.into_inner())
    } else if let Some(child) = path.strip_prefix('.') {
        let parent = column.as_struct_opt().ok_or_else(invalid)?;
        let (name, rest) = split_field(child);
        let (index, _) = parent.fields().find(name).ok_or_else(invalid)?;
        let mut fields = parent.fields().to_vec();
        let mut columns = parent.columns().to_vec();
        (fields[index], columns[index]) = shred_at(&fields[index], &columns[index], rest, target)?;
        Arc::new(StructArray::try_new(
            fields.into(),
            columns,
            parent.nulls().cloned(),
        )?)
    } else if let Some(rest) = path.strip_prefix("[]") {
        let nulls = column.nulls().cloned();
        match field.data_type() {
            DataType::List(element) => {
                let list = column.as_list::<i32>();
                let (field, values) = shred_at(element, list.values(), rest, target)?;
                Arc::new(ListArray::try_new(
                    field,
                    list.offsets().clone(),
                    values,
                    nulls,
                )?)
            }
            DataType::LargeList(element) => {
                let list = column.as_list::<i64>();
                let (field, values) = shred_at(element, list.values(), rest, target)?;
                Arc::new(LargeListArray::try_new(
                    field,
                    list.offsets().clone(),
                    values,
                    nulls,
                )?)
            }
            DataType::FixedSizeList(element, size) => {
                let list = column.as_fixed_size_list();
                let (field, values) = shred_at(element, list.values(), rest, target)?;
                Arc::new(FixedSizeListArray::try_new_with_length(
                    field,
                    *size,
                    values,
                    nulls,
                    list.len(),
                )?)
            }
            _ => return Err(invalid()),
        }
    } else {
        return Err(invalid());
    };
    let field = field
        .as_ref()
        .clone()
        .with_data_type(array.data_type().clone());
    Ok((Arc::new(field), array))
}

pub(super) fn encode_batches(
    batches: Vec<RecordBatch>,
    targets: &BTreeMap<String, DataType>,
) -> Result<Vec<RecordBatch>> {
    if targets.is_empty() {
        return Ok(batches);
    }
    for (name, target) in targets {
        validate_shredding_target(name, target)?;
    }
    batches
        .into_iter()
        .map(|batch| {
            let schema = batch.schema();
            let mut fields = schema.fields().to_vec();
            let mut columns = batch.columns().to_vec();
            for (name, target) in targets {
                let (root, path) = split_field(name);
                let index = schema.index_of(root)?;
                (fields[index], columns[index]) =
                    shred_at(&fields[index], &columns[index], path, target)?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
                columns,
            )?)
        })
        .collect()
}

// Validate logical input before normalization can drop a physical child or a
// shredding kernel can interpret unchecked bytes.
pub(super) fn validate(field: &Field, column: &ArrayRef) -> Result<()> {
    if !contains_variant(field) {
        return Ok(());
    }
    if field.has_valid_extension_type::<VariantType>() {
        let array = VariantArray::try_new(column.as_ref())?;
        if array.typed_value_column().is_some() {
            return Err(CoreError::Unsupported(format!(
                "supply logical unshredded Variant values for '{}'",
                field.name()
            )));
        }
        return crate::schema::variant::visit_logical_values(&array, field.name(), |_| {});
    }
    match field.data_type() {
        DataType::Struct(fields) => {
            for (child, values) in fields.iter().zip(column.as_struct().columns()) {
                validate(child, values)?;
            }
        }
        DataType::List(child) => validate(child, column.as_list::<i32>().values())?,
        DataType::LargeList(child) => validate(child, column.as_list::<i64>().values())?,
        DataType::FixedSizeList(child, _) => validate(child, column.as_fixed_size_list().values())?,
        _ => {}
    }
    Ok(())
}

pub(super) fn writer_options(
    schema: &Schema,
    props: WriterProperties,
) -> Result<ArrowWriterOptions> {
    let options = ArrowWriterOptions::new().with_properties(props);
    if !schema.fields().iter().any(|f| contains_variant(f)) {
        return Ok(options);
    }
    let converted = ArrowSchemaConverter::new().convert(schema)?;
    Ok(
        options.with_parquet_schema(SchemaDescriptor::new(variant_v1(
            &converted.root_schema_ptr(),
        )?)),
    )
}

// Arrow 59 omits specification_version; parquet-java interprets that as zero,
// while Spark's Variant reader accepts version 1. Keep the standard annotation
// and its encoding version explicit without changing physical fields or levels.
fn variant_v1(node: &TypePtr) -> Result<TypePtr> {
    if node.is_primitive() {
        return Ok(node.clone());
    }
    let info = node.get_basic_info();
    let logical = match info.logical_type_ref() {
        Some(LogicalType::Variant(version)) if version.specification_version.is_none() => {
            Some(LogicalType::variant(Some(1)))
        }
        other => other.cloned(),
    };
    let fields = node
        .get_fields()
        .iter()
        .map(variant_v1)
        .collect::<Result<Vec<_>>>()?;
    let mut builder = Type::group_type_builder(info.name())
        .with_converted_type(info.converted_type())
        .with_logical_type(logical)
        .with_fields(fields);
    if info.has_id() {
        builder = builder.with_id(Some(info.id()));
    }
    if info.has_repetition() {
        builder = builder.with_repetition(info.repetition());
    }
    Ok(Arc::new(builder.build()?))
}
