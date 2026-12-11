use lampas_shader::{
    LeafKind, MeshBuiltIn, OutputVariable, ScalarKind, ScalarType, StructMember, TypeShape,
};

fn scalar(kind: ScalarKind, width: u32) -> ScalarType {
    ScalarType { kind, width }
}

#[test]
fn scalar_type_size_uses_width_except_bool() {
    assert_eq!(scalar(ScalarKind::Float, 32).size(), 4);
    assert_eq!(scalar(ScalarKind::Float, 64).size(), 8);
    assert_eq!(scalar(ScalarKind::SignedInt, 16).size(), 2);
    assert_eq!(scalar(ScalarKind::UnsignedInt, 8).size(), 1);
    assert_eq!(scalar(ScalarKind::Bool, 1).size(), 4);
    assert_eq!(scalar(ScalarKind::Bool, 32).size(), 4);
}

#[test]
fn type_shape_scalar_size_and_align() {
    let shape = TypeShape::Scalar(scalar(ScalarKind::Float, 32));
    assert_eq!(shape.size(), 4);
    assert_eq!(shape.align(), 4);
}

#[test]
fn type_shape_vector_size_scales_and_align_is_scalar_size() {
    let shape = TypeShape::Vector {
        scalar: scalar(ScalarKind::Float, 32),
        count: 3,
    };
    assert_eq!(shape.size(), 12);
    assert_eq!(shape.align(), 4);
}

#[test]
fn type_shape_matrix_size_uses_column_stride() {
    let shape = TypeShape::Matrix {
        scalar: scalar(ScalarKind::Float, 32),
        column_count: 4,
        row_count: 3,
        column_stride: 16,
    };
    assert_eq!(shape.size(), 64);
    assert_eq!(shape.align(), 4);
}

#[test]
fn type_shape_array_size_uses_stride_and_last_element() {
    let shape = TypeShape::Array {
        element: Box::new(TypeShape::Scalar(scalar(ScalarKind::UnsignedInt, 32))),
        length: 5,
        stride: 8,
    };
    assert_eq!(shape.size(), 36);
    assert_eq!(shape.align(), 4);
}

#[test]
fn type_shape_empty_array_size_is_zero() {
    let shape = TypeShape::Array {
        element: Box::new(TypeShape::Scalar(scalar(ScalarKind::Float, 64))),
        length: 0,
        stride: 16,
    };
    assert_eq!(shape.size(), 0);
    assert_eq!(shape.align(), 8);
}

#[test]
fn type_shape_struct_align_is_max_member_align() {
    let shape = TypeShape::Struct {
        member: vec![
            StructMember {
                shape: TypeShape::Scalar(scalar(ScalarKind::UnsignedInt, 8)),
                offset: 0,
                built_in: None,
                per_primitive: false,
            },
            StructMember {
                shape: TypeShape::Scalar(scalar(ScalarKind::Float, 64)),
                offset: 8,
                built_in: None,
                per_primitive: false,
            },
        ],
        size: 16,
    };
    assert_eq!(shape.size(), 16);
    assert_eq!(shape.align(), 8);
}

#[test]
fn type_shape_empty_struct_align_is_one() {
    let shape = TypeShape::Struct {
        member: vec![],
        size: 0,
    };
    assert_eq!(shape.size(), 0);
    assert_eq!(shape.align(), 1);
}

#[test]
fn leaf_kind_scalar_and_vector_metrics() {
    let float64 = scalar(ScalarKind::Float, 64);
    let leaf = LeafKind::Scalar(float64);
    assert_eq!(leaf.size(), 8);
    assert_eq!(leaf.align(), 8);
    assert_eq!(leaf.scalar(), float64);
    let vector = LeafKind::Vector {
        scalar: scalar(ScalarKind::UnsignedInt, 32),
        count: 3,
    };
    assert_eq!(vector.size(), 12);
    assert_eq!(vector.align(), 4);
    assert_eq!(vector.scalar(), scalar(ScalarKind::UnsignedInt, 32));
}

fn output_variable(built_in: Option<MeshBuiltIn>) -> OutputVariable {
    OutputVariable {
        id: 7,
        name: String::new(),
        location: None,
        component: None,
        built_in,
        flat: false,
        per_primitive: false,
        element: TypeShape::Scalar(scalar(ScalarKind::Float, 32)),
        element_type: 3,
        array_type: 5,
        array_length: 4,
        element_stride: 4,
    }
}

#[test]
fn output_variable_indices_only_for_primitive_index_builtins() {
    assert!(output_variable(Some(MeshBuiltIn::PrimitivePointIndices)).indices());
    assert!(output_variable(Some(MeshBuiltIn::PrimitiveLineIndices)).indices());
    assert!(output_variable(Some(MeshBuiltIn::PrimitiveTriangleIndices)).indices());
    assert!(!output_variable(Some(MeshBuiltIn::Position)).indices());
    assert!(!output_variable(Some(MeshBuiltIn::PrimitiveId)).indices());
    assert!(!output_variable(None).indices());
}
