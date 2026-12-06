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
//! Typed path predicates over reconstructed Hudi Variant columns.
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::file::metadata::RowGroupMetaData;
use parquet::variant::{GetOptions, VariantPath, VariantPathElement, VariantType, variant_get};

use crate::Result;
use crate::error::CoreError;
use crate::expr::filter::{Filter, SchemableFilter};
use crate::statistics::variant_path_bounds;

/// A Variant path and the scalar Arrow type to extract. An empty path selects
/// the root. Missing paths, nulls and failed scalar casts yield SQL null.
#[derive(Debug, Clone)]
pub struct TypedVariantPath {
    elements: VariantPath<'static>,
    target: Arc<Field>,
}

impl TypedVariantPath {
    /// Parse Arrow path syntax, including quoted object keys and array indices.
    pub fn new(path: &str, as_type: DataType) -> Result<Self> {
        if !matches!(
            as_type,
            DataType::Boolean
                | DataType::Int32
                | DataType::Int64
                | DataType::Float64
                | DataType::Utf8
        ) {
            return Err(CoreError::Unsupported(format!(
                "unsupported Variant predicate type {as_type}"
            )));
        }
        let path = if path.is_empty() {
            VariantPath::default()
        } else {
            VariantPath::try_from(path)?
        };
        let path = path
            .iter()
            .map(|part| match part {
                VariantPathElement::Field { name } => VariantPathElement::field(name.to_string()),
                VariantPathElement::Index { index } => VariantPathElement::index(*index),
            })
            .collect();
        Ok(Self {
            elements: path,
            target: Arc::new(Field::new("result", as_type, true)),
        })
    }

    /// Extract one nullable scalar per input row from an extension-marked column.
    pub fn extract(&self, field: &Field, column: &ArrayRef) -> Result<ArrayRef> {
        field.try_extension_type::<VariantType>()?;
        Ok(variant_get(
            column,
            GetOptions::new_with_path(self.elements.clone())
                .with_as_type(Some(self.target.clone())),
        )?)
    }
}

/// A typed path comparison applied to the winning rows of a table read.
#[derive(Debug, Clone)]
pub struct VariantPredicate {
    path: TypedVariantPath,
    comparison: SchemableFilter,
}

impl VariantPredicate {
    /// Compare a path in the filter's root column using its operator and literals.
    pub fn new(filter: Filter, path: &str, as_type: DataType) -> Result<Self> {
        let path = TypedVariantPath::new(path, as_type.clone())?;
        let schema = Schema::new(vec![Field::new(&filter.field, as_type, true)]);
        if !filter.operator.is_multi_value() && filter.values.len() != 1 {
            return Err(CoreError::Schema(
                "Variant comparison requires one literal".into(),
            ));
        }
        let comparison = SchemableFilter::try_from((filter, &schema))?;
        Ok(Self { path, comparison })
    }

    /// Variant column containing the path.
    pub fn column(&self) -> &str {
        self.comparison.field.name()
    }

    /// Evaluate this predicate after schema reconciliation or record merging.
    pub fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        let schema = batch.schema();
        let index = schema.index_of(self.column())?;
        let values = self
            .path
            .extract(schema.field(index), batch.column(index))?;
        self.comparison.apply_comparison(&values)
    }

    pub(crate) fn rules_out(&self, group: &RowGroupMetaData) -> bool {
        let keys: Option<Vec<_>> = self
            .path
            .elements
            .iter()
            .map(|part| match part {
                VariantPathElement::Field { name } => Some(name.as_ref()),
                VariantPathElement::Index { .. } => None,
            })
            .collect();
        keys.and_then(|keys| variant_path_bounds(group, self.column(), &keys))
            .is_some_and(|bounds| {
                bounds.data_type == *self.comparison.field.data_type()
                    && self.comparison.rules_out(&bounds)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, cast::AsArray, types::Int64Type};
    use parquet::variant::json_to_variant;

    #[test]
    fn typed_extraction_distinguishes_zero_from_absent_or_uncastable() {
        let json: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"items":[{"a.b":0}]}"#),
            Some(r#"{"items":[{"a.b":"invalid"}]}"#),
            Some(r#"{"items":[{"a.b":null}]}"#),
            Some(r#"{"items":[]}"#),
            Some("null"),
            None,
        ]));
        let array = json_to_variant(&json).unwrap();
        let field = array.field("v");
        let value: ArrayRef = Arc::new(array.into_inner());
        let path = TypedVariantPath::new("items[0]['a.b']", DataType::Int64).unwrap();
        let out = path.extract(&field, &value).unwrap();
        assert_eq!(
            out.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(),
            [Some(0), None, None, None, None, None]
        );
    }
}
