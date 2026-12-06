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
//! Row-group bounds for logical Variant paths.
use super::ColumnStatistics;
use arrow_schema::DataType;
use parquet::basic::{ConvertedType, LogicalType, Type};
use parquet::file::metadata::RowGroupMetaData;

/// Bounds for a fully shredded scalar at an object path in a top-level Variant.
/// An empty path selects a scalar Variant itself. Each key is literal, including
/// dots in key names. Returns `None` when the footer cannot bound every row,
/// for repeated paths, or for types without a supported ordering.
pub fn variant_path_bounds(
    group: &RowGroupMetaData,
    column: &str,
    keys: &[&str],
) -> Option<ColumnStatistics> {
    let root = group
        .schema_descr()
        .root_schema()
        .get_fields()
        .iter()
        .find(|f| f.name() == column)?;
    if !matches!(
        root.get_basic_info().logical_type_ref(),
        Some(LogicalType::Variant(_))
    ) {
        return None;
    }
    let mut parts = vec![column, "typed_value"];
    for key in keys {
        parts.extend([*key, "typed_value"]);
    }
    let chunk = group
        .columns()
        .iter()
        .find(|c| c.column_path().parts() == parts.as_slice())?;
    let desc = chunk.column_descr();
    let stats = chunk.statistics()?;
    // Any null typed slot may carry a matching residual, even if all the
    // remaining typed values are outside the predicate range.
    if desc.max_rep_level() != 0
        || chunk.num_values() != group.num_rows()
        || stats.null_count_opt() != Some(0)
        || !stats.min_is_exact()
        || !stats.max_is_exact()
    {
        return None;
    }
    let ty = match (
        desc.physical_type(),
        desc.logical_type_ref(),
        desc.converted_type(),
    ) {
        (Type::BOOLEAN, None, ConvertedType::NONE) => DataType::Boolean,
        (Type::INT32, None, ConvertedType::NONE) => DataType::Int32,
        (Type::INT64, None, ConvertedType::NONE) => DataType::Int64,
        (Type::INT32, Some(LogicalType::Integer(i)), _) if i.is_signed && i.bit_width == 32 => {
            DataType::Int32
        }
        (Type::INT64, Some(LogicalType::Integer(i)), _) if i.is_signed && i.bit_width == 64 => {
            DataType::Int64
        }
        (Type::BYTE_ARRAY, Some(LogicalType::String), _) if !stats.is_min_max_deprecated() => {
            DataType::Utf8
        }
        _ => return None,
    };
    if ty == DataType::Utf8 {
        std::str::from_utf8(stats.min_bytes_opt()?).ok()?;
        std::str::from_utf8(stats.max_bytes_opt()?).ok()?;
    }
    let bounds = ColumnStatistics::from_parquet_statistics(column, &ty, stats);
    bounds.min_value.as_ref()?;
    bounds.max_value.as_ref()?;
    Some(bounds)
}
