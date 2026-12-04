# <Model and precision> on <accelerator>

<Describe the supported input modalities, host CPU architecture, accelerator count and memory, and tensor parallel size.>

## Environment

| Component | Tested configuration |
|---|---|
| Host CPU and OS | <CPU architecture, Docker platform, Linux distribution> |
| Accelerator and host driver | <model, memory per card, card count, driver version> |
| Container runtime | <vendor runtime, PyTorch, Python and vLLM versions> |
| Model weights | <ModelScope repository, precision and revision> |

## Pull the image

Run the following commands in the same shell on the host.

```bash
export IMAGE_REF='harbor.baai.ac.cn/flagrelease-public/<image>:<release-tag>'
docker pull "$IMAGE_REF"
```

Published manifest: `sha256:<digest>`.

## Download the weights

```bash
export MODEL_DIR='/data/models/<model-directory>'
modelscope download '<organization>/<model>' \
  --revision '<tested-revision>' --local-dir "$MODEL_DIR"
```

## Start the inference server

<!-- Replace the array with the exact device mappings, driver mounts and IPC options tested on the target host. The example assumes that the image starts vLLM through its default entry point and serves on container port 8000. If a separate command is required, include the tested command. -->
```bash
device_args=('<tested-device-and-driver-options>')
docker run -d --name model-server "${device_args[@]}" \
  -v "$MODEL_DIR:/model:ro" -p 127.0.0.1:8000:8000 "$IMAGE_REF"
docker logs -f model-server
```

<Give the server-ready log message and the tested vLLM arguments. Include any required image entry point, model path, served name, context length and parallelism.>

## Send a request

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<served-model-name>","messages":[{"role":"user","content":"What is 2 plus 2?"}],"temperature":0,"max_tokens":128}'
```

<Give the expected answer. Include a tested image request for a vision release.>

## Results

<Report measured scores with dataset sizes. For throughput, state batch size, input and output token counts, and whether timing includes the wait for the first token.>
