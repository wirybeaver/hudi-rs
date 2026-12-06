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

//! SQL access to typed Variant paths.
use arrow_schema::{DataType, Schema};
use datafusion::prelude::SessionContext;
use datafusion_common::{DataFusionError, Result, ScalarValue};
use datafusion_expr::{
    ColumnarValue, Expr, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use hudi_core::expr::{
    ExprOperator,
    filter::Filter,
    variant::{TypedVariantPath, VariantPredicate},
};

#[derive(Debug, PartialEq, Eq, Hash)]
struct VariantGet {
    name: &'static str,
    target: DataType,
    signature: Signature,
}

/// Register two-argument SQL functions such as `variant_get_int64(v, 'items[0].qty')`.
/// Each function takes a Variant column and a literal path.
pub fn register_variant_functions(context: &SessionContext) {
    for (name, target) in [
        ("variant_get_int32", DataType::Int32),
        ("variant_get_int64", DataType::Int64),
        ("variant_get_boolean", DataType::Boolean),
        ("variant_get_string", DataType::Utf8),
        ("variant_get_double", DataType::Float64),
    ] {
        context.register_udf(ScalarUDF::from(VariantGet {
            name,
            target,
            signature: Signature::any(2, Volatility::Immutable),
        }));
    }
}

impl ScalarUDFImpl for VariantGet {
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(self.target.clone())
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ColumnarValue::Scalar(path) = &args.args[1] else {
            return Err(DataFusionError::Execution(
                "Variant path must be a string literal".into(),
            ));
        };
        let path = path.try_as_str().flatten().ok_or_else(|| {
            DataFusionError::Execution("Variant path must be a non-null string".into())
        })?;
        let path = TypedVariantPath::new(path, self.target.clone())
            .map_err(|e| super::external_error("Variant path", e))?;
        let values = args.args[0].clone().into_array(args.number_rows)?;
        let result = path
            .extract(&args.arg_fields[0], &values)
            .map_err(|e| super::external_error(self.name, e))?;
        Ok(ColumnarValue::Array(result))
    }
}

// Lower only calls to this UDF implementation and a same-type, non-null literal.
// DataFusion keeps the original comparison as an inexact scan filter.
pub(super) fn predicate(schema: &Schema, expr: &Expr) -> Option<VariantPredicate> {
    let Expr::BinaryExpr(binary) = expr else {
        return None;
    };
    let (call, literal, op) = match (&*binary.left, &*binary.right) {
        (Expr::ScalarFunction(call), Expr::Literal(literal, _)) => (call, literal, binary.op),
        (Expr::Literal(literal, _), Expr::ScalarFunction(call)) => {
            (call, literal, binary.op.swap()?)
        }
        _ => return None,
    };
    let get = call.func.inner().downcast_ref::<VariantGet>()?;
    let [Expr::Column(column), Expr::Literal(path, _)] = call.args.as_slice() else {
        return None;
    };
    if !hudi_core::schema::variant::contains_variant(schema.field_with_name(&column.name).ok()?)
        || literal.is_null()
        || literal.data_type() != get.target
    {
        return None;
    }
    let op = match op {
        Operator::Eq => ExprOperator::Eq,
        Operator::NotEq => ExprOperator::Ne,
        Operator::Lt => ExprOperator::Lt,
        Operator::LtEq => ExprOperator::Lte,
        Operator::Gt => ExprOperator::Gt,
        Operator::GtEq => ExprOperator::Gte,
        _ => return None,
    };
    let value = match literal {
        ScalarValue::Utf8(Some(value)) => value.clone(),
        _ => literal.to_string(),
    };
    VariantPredicate::new(
        Filter::new(column.name.clone(), op, vec![value]).ok()?,
        path.try_as_str().flatten()?,
        get.target.clone(),
    )
    .ok()
}
