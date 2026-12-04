// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Resize in default domain from version 13 to 12.
//
// Opset 13 made the `scales` input optional (it can be omitted when `sizes`
// is given), while opset 12 requires it and selects `sizes` with an empty
// scales tensor. Opset 13 also added bfloat16 to the input/output types,
// which opset 12 does not allow.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "onnx/common/assertions.h"
#include "onnx/version_converter/adapters/adapter.h"
#include "onnx/version_converter/adapters/type_restriction.h"

namespace ONNX_NAMESPACE::version_conversion {

class Resize_13_12 final : public TypeRestriction {
 public:
  Resize_13_12() : TypeRestriction("Resize", OpSetID(13), OpSetID(12), {TensorProto_DataType_BFLOAT16}) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    adapt_type_restriction(graph, node);
    adapt_resize_13_12(graph, node);
    return node;
  }

 private:
  // Whether the tensor behind `value` is empty (has zero elements).
  // Returns false when it cannot be determined.
  static bool isEmptyTensor(const std::shared_ptr<Graph>& graph, const Value* value) {
    const Node* producer = value->node();
    if (producer->kind() == kConstant && producer->domain().empty()) {
      if (producer->hasAttribute(kvalue)) {
        return producer->t(kvalue).elem_num() == 0;
      }
      const Symbol kValueFloats("value_floats");
      if (producer->hasAttribute(kValueFloats)) {
        return producer->fs(kValueFloats).empty();
      }
      const Symbol kValueInts("value_ints");
      if (producer->hasAttribute(kValueInts)) {
        return producer->is(kValueInts).empty();
      }
    }
    if (graph->is_constant_initializer(value)) {
      for (const auto& initializer : graph->initializers()) {
        if (initializer.name() == value->uniqueName()) {
          return initializer.elem_num() == 0;
        }
      }
    }
    if (value->has_sizes()) {
      for (const Dimension& dim : value->sizes()) {
        if (dim.is_int && dim.dim == 0) {
          return true;
        }
      }
    }
    return false;
  }

  static void materializeEmptyFloat(const std::shared_ptr<Graph>& graph, Node* node, size_t index) {
    Tensor empty;
    empty.elem_type() = TensorProto_DataType_FLOAT;
    empty.sizes() = std::vector<int64_t>{0};
    Node* constant = graph->create(kConstant);
    constant->insertBefore(node);
    constant->t_(kvalue, empty);
    node->replaceInput(index, constant->output());
  }

  void adapt_resize_13_12(const std::shared_ptr<Graph>& graph, Node* node) const {
    const ArrayRef<Value*>& inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() >= 3, "Resize requires a scales or sizes input.")
    if (inputs[1]->node()->kind() == kUndefined) {
      // Roi is required by the old schema, even for modes that ignore it.
      materializeEmptyFloat(graph, node, 1);
    }
    const bool has_scales = inputs[2]->node()->kind() != kUndefined;
    const bool has_sizes =
        inputs.size() > 3 && inputs[3]->node()->kind() != kUndefined && !isEmptyTensor(graph, inputs[3]);
    if (!has_sizes) {
      if (inputs.size() > 3) {
        node->removeInput(3);
      }
      return;
    }
    ONNX_ASSERTM(
        !has_scales || isEmptyTensor(graph, inputs[2]),
        "Resize must specify exactly one of 'scales' and 'sizes', but both are specified.")
    if (!has_scales) {
      // The required empty scales tensor selects sizes in opset 12.
      materializeEmptyFloat(graph, node, 2);
    }
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
