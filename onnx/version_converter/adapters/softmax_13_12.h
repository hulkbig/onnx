// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Softmax, LogSoftmax and Hardmax from version 13 to 12.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "onnx/version_converter/adapters/type_restriction.h"

namespace ONNX_NAMESPACE::version_conversion {

class Softmax_13_12 final : public TypeRestriction {
 public:
  explicit Softmax_13_12(const std::string& op_name)
      : TypeRestriction(op_name, OpSetID(13), OpSetID(12), {TensorProto_DataType_BFLOAT16}) {}

  Node* adapt(std::shared_ptr<Graph> graph, Node* node) const override {
    ONNX_ASSERTM(node->inputs().size() >= 1, "Softmax family node must have at least 1 input")
    adapt_type_restriction(graph, node);
    Value* input = node->inputs()[0];
    Node* flatten = input->node();
    const bool is_flatten = flatten->kind() == kFlatten && flatten->domain().empty();
    if (is_flatten) {
      ONNX_ASSERTM(flatten->inputs().size() >= 1, "Flatten node must have at least 1 input")
    }

    const auto uses = node->output()->uses();
    for (const auto& use : uses) {
      if (use.user->kind() == kReshape) {
        ONNX_ASSERTM(!use.user->outputs().empty(), "Reshape node must have at least 1 output")
      }
    }
    int64_t axis = getValidatedAxis(node, input, -1);
    const int64_t rank = is_flatten ? 2 : (input->has_sizes() ? static_cast<int64_t>(input->sizes().size()) : -1);
    if (rank >= 0) {
      ONNX_ASSERTM(axis >= -rank && axis < rank, "Invalid Softmax family axis for the input rank")
      if (axis < 0) {
        axis += rank;
      }
    } else {
      // The last axis has equivalent semantics without any rank information.
      ONNX_ASSERTM(axis == -1, "Cannot downgrade a non-last Softmax family axis with unknown input rank")
    }

    // Cancel only the exact inverse shape transformation used by the upgrader.
    if (is_flatten && axis == 1 && uses.size() == 1 && uses.front().offset == 0) {
      Node* reshape = uses.front().user;
      if (reshape->kind() == kReshape && reshape->domain().empty() && reshape->inputs().size() == 2) {
        const Symbol kShape("Shape");
        Node* shape = reshape->inputs()[1]->node();
        Value* original = flatten->inputs()[0];
        if (shape->kind() == kShape && shape->domain().empty() && !shape->hasAttributes() &&
            shape->inputs().size() == 1 && shape->inputs()[0] == original && original->has_sizes()) {
          // In opset 13, a zero in Reshape's shape means copy that
          // dimension from its (flattened) input, not a literal zero.
          const bool nonempty_shape =
              std::all_of(original->sizes().begin(), original->sizes().end(), [](const Dimension& dim) {
                return dim.is_int && dim.dim > 0;
              });
          const auto original_rank = static_cast<int64_t>(original->sizes().size());
          int64_t flatten_axis = flatten->hasAttribute(kaxis) ? flatten->i(kaxis) : 1;
          if (flatten_axis < 0) {
            flatten_axis += original_rank;
          }
          // Flatten accepts axis == rank, which is not an axis of the old operator.
          if (nonempty_shape && flatten_axis >= 0 && flatten_axis < original_rank) {
            node->i_(kaxis, flatten_axis);
            node->replaceInput(0, original);
            reshape->output()->replaceAllUsesWith(node->output());
            reshape->destroy();
            if (flatten->output()->uses().empty()) {
              flatten->destroy();
            }
            if (shape->output()->uses().empty()) {
              shape->destroy();
            }
            return node;
          }
        }
      }
    }

    if (rank < 0 || axis == rank - 1) {
      node->i_(kaxis, axis);
      return node;
    }

    // Opset 12 flattens the suffix beginning at axis. Make it a single
    // dimension by moving the selected axis to the end, then restore layout.
    std::vector<int64_t> perm;
    for (int64_t i = 0; i < rank; ++i) {
      if (i != axis) {
        perm.push_back(i);
      }
    }
    perm.push_back(axis);
    std::vector<int64_t> inverse(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
      inverse[perm[i]] = static_cast<int64_t>(i);
    }
    const Symbol kTranspose("Transpose");
    const Symbol kPerm("perm");
    Node* to_last = graph->create(kTranspose);
    to_last->addInput(input);
    to_last->insertBefore(node);
    to_last->output()->setElemType(input->elemType());
    if (input->has_sizes()) {
      std::vector<Dimension> transposed;
      for (const auto i : perm) {
        transposed.push_back(input->sizes().at(i));
      }
      to_last->output()->setSizes(transposed);
    }
    to_last->is_(kPerm, std::move(perm));
    node->replaceInput(0, to_last->output());
    node->i_(kaxis, rank - 1);

    Node* restore = graph->create(kTranspose);
    restore->is_(kPerm, std::move(inverse));
    restore->insertAfter(node);
    auto* output = node->output();
    output->replaceAllUsesWith(restore->output());
    restore->addInput(output);
    if (to_last->output()->has_sizes()) {
      output->setSizes(to_last->output()->sizes());
    } else {
      output->wipeSizes();
    }
    return node;
  }
};

} // namespace ONNX_NAMESPACE::version_conversion
