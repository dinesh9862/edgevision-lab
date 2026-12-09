
import torch
import statistics


def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


def calculate_state_size(model):

    total_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )

    return total_bytes / (1024 ** 2)


def benchmark_gpu(
    model,
    input_tensor,
    warmup_iterations=30,
    benchmark_iterations=100,
    repeats=5
):

    model.eval()

    # Warm-up
    with torch.inference_mode():

        for _ in range(warmup_iterations):
            model(input_tensor)

    torch.cuda.synchronize()

    # Reset peak memory measurement
    torch.cuda.reset_peak_memory_stats()

    repeat_latencies = []

    for _ in range(repeats):

        start_events = []
        end_events = []

        with torch.inference_mode():

            for _ in range(benchmark_iterations):

                start = torch.cuda.Event(
                    enable_timing=True
                )

                end = torch.cuda.Event(
                    enable_timing=True
                )

                start.record()

                model(input_tensor)

                end.record()

                start_events.append(start)
                end_events.append(end)

        torch.cuda.synchronize()

        iteration_times = [
            start.elapsed_time(end)
            for start, end in zip(
                start_events,
                end_events
            )
        ]

        repeat_latencies.append(
            statistics.mean(iteration_times)
        )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    return {
        "median_latency_ms": statistics.median(
            repeat_latencies
        ),

        "mean_latency_ms": statistics.mean(
            repeat_latencies
        ),

        "std_latency_ms": (
            statistics.stdev(repeat_latencies)
            if len(repeat_latencies) > 1
            else 0
        ),

        "peak_gpu_memory_mb": peak_memory,

        "repeat_latencies_ms": repeat_latencies
    }


def benchmark_model(
    model,
    input_tensor,
    warmup_iterations,
    benchmark_iterations,
    repeats
):

    total_params, trainable_params = (
        count_parameters(model)
    )

    state_size = calculate_state_size(model)

    metrics = benchmark_gpu(
        model=model,
        input_tensor=input_tensor,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats
    )

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "state_dict_tensor_size_mb": state_size,
        **metrics
    }
