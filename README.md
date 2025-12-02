# Essay AI – Offline Essay Scoring Model + FastAPI Server

This project provides a complete pipeline to:

- Train an offline-capable essay scoring model (HuggingFace transformer).
- Configure a rubric with multiple scoring metrics and weights.
- Run offline inference with configurable feedback.
- Serve a production-ready FastAPI API, deployable on a VPS behind NGINX + Gunicorn + Uvicorn.

---

## 1. Project Structure

```text
essay_ai/
  configs/
    rubric.yaml
    feedback_rules.yaml
  models/
    v1/                # Will be created after training (or additional versions v2, v3, ...)
      config.json
      pytorch_model.bin
      tokenizer_config.json
      ... (tokenizer files)
      metadata.json
  src/
    train.py
    inference.py
    api_server.py
    rubric_loader.py
    feedback_generator.py
    utils.py
  requirements.txt
  README.md
