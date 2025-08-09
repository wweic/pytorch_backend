def test_water():
    import copy
    import time
    import torch
    import torch.cuda.nvtx as nvtx
    
    with open("preprocessor_output.pt", "rb") as f:
        preprocessor_output = torch.load(f)
    with open("model.pt", "rb") as f:
        model = torch.jit.load(f)
    
    # Create 52 copies at the beginning for continuous inference (50 warmup + 1 final)
    preprocessor_output_copies = [copy.deepcopy(preprocessor_output) for _ in range(52)]
        
    for i in range(50):
        start_time = time.perf_counter()
        with torch.no_grad():
            nvtx.range_push(f"warmup_inference_{i}")
            _ = model(preprocessor_output_copies[i])
            nvtx.range_pop()
        print(f"Warmup time taken: {1000 * (time.perf_counter() - start_time):.2f} milliseconds")
    print("final result:")
    start_time = time.perf_counter()
    with torch.no_grad():
        nvtx.range_push("final_inference")
        output = model(preprocessor_output_copies[51])  # Use the 52nd copy for final inference
        nvtx.range_pop()
    print(f"Deploy model time taken: {1000 * (time.perf_counter() - start_time):.2f} milliseconds")
    
    # Get the string representation of model.graph_for(preprocessor_output_copy)
    graph_str = str(model.graph_for(preprocessor_output_copies[51]))
    
    # Save graph_str to jit_graph.txt file
    with open("jit_graph.txt", "w") as f:
        f.write(graph_str)
    
    return output, model, preprocessor_output_copies[51], graph_str

if __name__ == "__main__":
    test_water()