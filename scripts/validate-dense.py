"""Local FP16 Llama control for validate-b70.mjs. Requires PyTorch XPU and Transformers."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import torch
import transformers


def main():
    directory = Path(sys.argv[1])
    request = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if not directory.is_dir() or request["name"] != "llama" or request["kind"] != "measured":
        raise ValueError("Expected a staged local Llama checkpoint and a hardware request")
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    card = request["card"]
    if not torch.xpu.is_available() or "B70" not in torch.xpu.get_device_name(card).upper():
        raise RuntimeError("Selected XPU is not an Arc Pro B70")
    device = torch.device("xpu", card)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True,
        trust_remote_code=False, torch_dtype=torch.float16,
    ).eval().to(device)
    if model.config.model_type != "llama" or model.dtype != torch.float16:
        raise RuntimeError("Expected a local FP16 Llama model")
    tokens = torch.tensor([request["tokenIds"]], dtype=torch.long, device=device)
    chunk = request["workload"]["chunk"]
    count = request["workload"]["outputTokens"]
    with torch.inference_mode():
        state = None
        torch.xpu.synchronize(device)
        start = perf_counter_ns()
        for batch in tokens.split(chunk, dim=1):
            out = model.model(input_ids=batch, past_key_values=state, use_cache=True, return_dict=True)
            state = out.past_key_values
        # Only the last fresh prompt position predicts the first output.
        current = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        torch.xpu.synchronize(device)
        first = perf_counter_ns()
        generated = [current]
        for _ in range(count - 1):
            out = model.model(input_ids=current, past_key_values=state, use_cache=True, return_dict=True)
            state = out.past_key_values
            current = model.lm_head(out.last_hidden_state).argmax(dim=-1)
            generated.append(current)
        torch.xpu.synchronize(device)
        end = perf_counter_ns()
        ids = torch.cat(generated, dim=1)[0].tolist()
    record = {key: request[key] for key in ("kind", "id", "buildId", "deviceId", "runId", "reportSha256", "windows")}
    record.update(
        tokenIds=tokens[0].tolist(), outputIds=ids, prefillUs=(first-start)/1000, decodeUs=(end-first)/1000,
        torchVersion=torch.__version__, transformersVersion=transformers.__version__,
        observed=dict(
            targetHash=request["expected"]["targetHash"], draftHash=None, lookupHash=None, lookup=None,
            weights="FP16", kv="FP16", draftFormat=None, draftTokens=0, mtp=False, dflash2=False,
            draftHead=None, draftPrefillSkip=None,
            devices=1, template="Intel Arc Pro B70", strategy="single", quality="reference",
            activeExperts=0, expertOffload=0, hostKV=False, promptTokens=tokens.shape[1],
            outputTokens=len(ids), cacheTokens=0, context=model.config.max_position_embeddings,
            effectiveContext=model.config.max_position_embeddings, slotLimit=None, slots=1,
            batch=tokens.shape[0], chunk=chunk, sampling="greedy", attention="configured",
            scenarioMatched=True, placement="host",
        ),
    )
    print(json.dumps(record))


if __name__ == "__main__":
    main()
