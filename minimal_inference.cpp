#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/script.h>
#include <torch/torch.h>

// Include NVTX for profiling
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

void
printTensor(const torch::Tensor& tensor, const std::string& name)
{
  std::cout << name << ":\n";
  std::cout << "  Shape: [";
  auto sizes = tensor.sizes();
  for (size_t i = 0; i < sizes.size(); ++i) {
    std::cout << sizes[i];
    if (i < sizes.size() - 1)
      std::cout << ", ";
  }
  std::cout << "]\n";
  std::cout << "  Device: " << tensor.device() << "\n";
  std::cout << "  Dtype: " << tensor.dtype() << "\n";

  if (tensor.numel() <= 10) {
    std::cout << "  Values: " << tensor << "\n";
  } else {
    std::cout << "  First 10 values: " << tensor.flatten().slice(0, 0, 10)
              << "\n";
  }
}


void
printOutput(const torch::jit::IValue& output)
{
  if (output.isTensor()) {
    printTensor(output.toTensor(), "Output");
  } else if (output.isList()) {
    auto list = output.toList();
    std::cout << "Output is a list with " << list.size() << " elements\n";
    for (size_t i = 0; i < list.size(); ++i) {
      if (list.get(i).isTensor()) {
        printTensor(list.get(i).toTensor(), "  Element " + std::to_string(i));
      }
    }
  } else if (output.isTuple()) {
    auto tuple = output.toTuple();
    auto elements = tuple->elements();
    std::cout << "Output is a tuple with " << elements.size() << " elements\n";
    for (size_t i = 0; i < elements.size(); ++i) {
      if (elements[i].isTensor()) {
        printTensor(elements[i].toTensor(), "  Element " + std::to_string(i));
      }
    }
  } else if (output.isGenericDict()) {
    auto dict = output.toGenericDict();
    std::cout << "Output is a dictionary with " << dict.size() << " entries\n";
    for (auto& pair : dict) {
      if (pair.key().isString() && pair.value().isTensor()) {
        printTensor(pair.value().toTensor(), "  " + pair.key().toStringRef());
      }
    }
  } else {
    std::cout << "Output type: " << output.tagKind() << "\n";
  }
}

torch::jit::IValue
loadPickledInput(const std::string& filepath)
{
  // Simple loading logic from src/libtorch.cc
  std::ifstream loaded_inputs_file(filepath, std::ios::binary);
  if (!loaded_inputs_file.is_open()) {
    throw std::runtime_error("Cannot open input file: " + filepath);
  }

  // Read the entire file into a vector
  loaded_inputs_file.seekg(0, std::ios::end);
  size_t file_size = loaded_inputs_file.tellg();
  loaded_inputs_file.seekg(0, std::ios::beg);

  std::vector<char> buffer(file_size);
  loaded_inputs_file.read(buffer.data(), file_size);
  loaded_inputs_file.close();

  // Deserialize the IValue using PyTorch's pickle format
  torch::jit::IValue loaded_input_dict = torch::jit::pickle_load(buffer);

  std::cout << "Successfully loaded inputs from " << filepath << "\n";
  return loaded_input_dict;
}

torch::Dict<std::string, torch::Tensor>
convertToDict(const torch::jit::IValue& input)
{
  torch::Dict<std::string, torch::Tensor> result;

  if (input.isGenericDict()) {
    auto dict = input.toGenericDict();
    for (auto& pair : dict) {
      if (pair.key().isString() && pair.value().isTensor()) {
        result.insert(pair.key().toStringRef(), pair.value().toTensor());
      }
    }
  } else {
    throw std::runtime_error("Input is not a dictionary");
  }

  return result;
}

std::vector<torch::jit::IValue>
copyInputs(const std::vector<torch::jit::IValue>& inputs)
{
  std::vector<torch::jit::IValue> inputs_copy;
  for (const auto& input : inputs) {
    if (input.isTensor()) {
      inputs_copy.push_back(input.toTensor().clone());
    } else if (input.isGenericDict()) {
      auto dict = input.toGenericDict();
      torch::Dict<std::string, torch::Tensor> copied_dict;
      for (auto& pair : dict) {
        if (pair.key().isString() && pair.value().isTensor()) {
          copied_dict.insert(
              pair.key().toStringRef(), pair.value().toTensor().clone());
        }
      }
      inputs_copy.push_back(copied_dict);
    } else {
      inputs_copy.push_back(input);
    }
  }
  return inputs_copy;
}

int
main(int argc, const char* argv[])
{
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <model.pt> [input.pt] [--cuda]\n";
    return -1;
  }

  std::string model_path = argv[1];
  std::string input_path = "input.pt";
  bool use_cuda = true;

  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--cuda") {
      use_cuda = true;
    } else if (i == 2 && arg != "--cuda") {
      input_path = arg;
    }
  }

  torch::Device device = torch::kCPU;
  if (use_cuda) {
    if (torch::cuda::is_available()) {
      device = torch::kCUDA;
      std::cout << "Using CUDA device\n";
    } else {
      std::cerr << "CUDA requested but not available, using CPU\n";
    }
  } else {
    std::cout << "Using CPU device\n";
  }

  try {
    // Enable graph-level optimizations for better fusion
    torch::jit::setGraphExecutorOptimize(true);

    // Enable advanced fusion passes
    torch::jit::setTensorExprFuserEnabled(true);

    // TensorExpr fuser is already enabled above

    // Configure fusion strategy to match Python performance
    // Aggressive fusion with deeper bailout for more kernel fusion
    // opportunities
    torch::jit::FusionStrategy strategy = {
        {torch::jit::FusionBehavior::STATIC,
         3},  // Increased from 2 for more aggressive static fusion
        {torch::jit::FusionBehavior::DYNAMIC, 15}
        // Increased from 10 for more dynamic fusion
    };
    torch::jit::setFusionStrategy(strategy);

    // Enable profiling mode for runtime optimizations and graph optimization
    torch::jit::getProfilingMode() = false;
    torch::jit::getExecutorMode() = false;

    // Configure CUDA optimizations for maximum performance
    if (use_cuda && torch::cuda::is_available()) {
      // Enable cuDNN with optimal settings
      at::globalContext().setUserEnabledCuDNN(true);

      // Enable fast math operations
      at::globalContext().setUserEnabledMkldnn(true);
    }

    // Enable inference mode - supersedes NoGradGuard
    torch::InferenceMode infer_guard(true);

    // Also use NoGradGuard as in libtorch.cc
    torch::NoGradGuard no_grad;

    std::cout << "\n=== Loading model from: " << model_path << " ===\n";
    torch::jit::script::Module module = torch::jit::load(model_path, device);
    module.eval();

    // Initialize thread pools AFTER model loading and CUDA context setup
    at::init_num_threads();
    at::set_num_threads(at::get_num_threads());

    const auto& method = module.get_method("forward");
    const auto& schema = method.function().getSchema();
    const auto& arguments = schema.arguments();

    bool is_dict_input = false;
    if (arguments.size() > 0) {
      const auto& first_arg_type = arguments[0].type();
      if (first_arg_type->kind() == c10::TypeKind::DictType) {
        is_dict_input = true;
        std::cout << "Model expects Dict input\n";
      } else {
        std::cout << "Model expects Tensor input(s)\n";
      }
    }

    std::cout << "\n=== Loading input from: " << input_path << " ===\n";
    auto loaded_input = loadPickledInput(input_path);

    std::vector<torch::jit::IValue> inputs;

    if (is_dict_input) {
      if (loaded_input.isGenericDict()) {
        std::cout << "Loaded dictionary with "
                  << loaded_input.toGenericDict().size() << " entries\n";

        auto dict = loaded_input.toGenericDict();
        for (auto& pair : dict) {
          if (pair.key().isString() && pair.value().isTensor()) {
            auto tensor = pair.value().toTensor();
            printTensor(
                tensor.to(device),
                "  Input['" + pair.key().toStringRef() + "']");
          }
        }

        if (device != torch::kCPU) {
          torch::Dict<std::string, torch::Tensor> cuda_dict;
          for (auto& pair : dict) {
            if (pair.key().isString() && pair.value().isTensor()) {
              auto tensor = pair.value().toTensor().to(device);
              cuda_dict.insert(pair.key().toStringRef(), tensor);
            }
          }
          inputs.push_back(cuda_dict);
        } else {
          torch::Dict<std::string, torch::Tensor> cpu_dict;
          for (auto& pair : dict) {
            if (pair.key().isString() && pair.value().isTensor()) {
              auto tensor = pair.value().toTensor();
              cpu_dict.insert(pair.key().toStringRef(), tensor);
            }
          }
          inputs.push_back(cpu_dict);
        }
      } else {
        throw std::runtime_error(
            "Model expects Dict input but loaded data is not a dictionary");
      }
    } else {
      // The inputs.bin file saved by libtorch.cc contains a dictionary
      // even when the model doesn't expect dict input - it's wrapped as a
      // single IValue Need to move tensors to the correct device if using CUDA
      if (loaded_input.isGenericDict() && device != torch::kCPU) {
        // If it's a dictionary, move all tensors to the device
        auto dict = loaded_input.toGenericDict();
        torch::Dict<std::string, torch::Tensor> device_dict;
        for (auto& pair : dict) {
          if (pair.key().isString() && pair.value().isTensor()) {
            auto tensor = pair.value().toTensor().to(device);
            device_dict.insert(pair.key().toStringRef(), tensor);
          }
        }
        inputs.push_back(device_dict);
        std::cout << "Moved dictionary tensors to " << device << "\n";
      } else if (loaded_input.isTensor() && device != torch::kCPU) {
        // If it's a single tensor, move it to the device
        auto tensor = loaded_input.toTensor().to(device);
        inputs.push_back(tensor);
        std::cout << "Moved tensor to " << device << "\n";
      } else if (loaded_input.isTensor()) {
        // CPU tensor
        auto tensor = loaded_input.toTensor();
        inputs.push_back(tensor);
        std::cout << "Using CPU tensor for forward pass\n";
      } else {
        // For other types, use as-is
        inputs.push_back(loaded_input);
        std::cout << "Using loaded input directly for forward pass\n";
      }
    }

    std::cout << "\n=== Running inference ===\n";

    // Pre-create input copies for warmup and final inference
    constexpr int warmup_runs = 30;
    std::vector<std::vector<torch::jit::IValue>> input_copies(warmup_runs + 1);
    for (int i = 0; i <= warmup_runs; i++) {
      input_copies[i] = copyInputs(inputs);
    }

    std::cout << "Warmup..." << std::endl;
    for (int i = 0; i < warmup_runs; i++) {
      auto start_time = std::chrono::high_resolution_clock::now();
      std::string range_name = "warmup_inference_" + std::to_string(i);
      std::cout << range_name << " " << " start " << std::endl;
      nvtxRangePush(range_name.c_str());
      auto output = module.forward(input_copies[i]);
      nvtxRangePop();
      auto end_time = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
          end_time - start_time);
      std::cout << "Warmup " << i << " time: " << duration.count() << "ms"
                << std::endl;
    }
    std::cout << "Warmup done" << std::endl;

    std::cout << "Running inference..." << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    // Run inference using the last pre-created input copy
    nvtxRangePush("final_inference");
    auto output = module.forward(input_copies[warmup_runs]);
    nvtxRangePop();

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    std::cout << "Inference time: " << duration.count() << "ms" << std::endl;

    // std::cout << "\n=== Results ===\n";
    // printOutput(output);

    std::cout << "\n=== Inference completed successfully ===\n";
  }
  catch (const c10::Error& e) {
    std::cerr << "LibTorch error: " << e.what() << "\n";
    return -1;
  }
  catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return -1;
  }

  return 0;
}