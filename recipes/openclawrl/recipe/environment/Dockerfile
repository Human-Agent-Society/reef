# The image of the OpenClaw-RL recipe's rounds: Python, Reef's client, whose reef_client.recipe the script imports, and
# the PRM's tokenizer. The script renders each reply and each judge prompt with the tokenizer, as the reference does;
# transformers loads a tokenizer without torch, and renders its chat template with jinja2, which it does not install.
# The build renders one message, so an image that cannot render does not build. A deployment whose PRM is another model
# changes PRM_TOKENIZER.
FROM python:3.12-slim
ARG PRM_TOKENIZER=Qwen/Qwen3-4B-Thinking-2507
RUN pip install --no-cache-dir "reef-client>=0.14" "transformers>=4.51,<5" "jinja2>=3.1" \
    && python -c "from transformers import AutoTokenizer; \
tokenizer = AutoTokenizer.from_pretrained('${PRM_TOKENIZER}'); \
tokenizer.apply_chat_template([{'role': 'user', 'content': 'test'}], tokenize=False); \
tokenizer.save_pretrained('/opt/prm-tokenizer')"
