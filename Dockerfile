FROM public.ecr.aws/lambda/python:3.12

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN python -m pip install --no-cache-dir \
    --target "${LAMBDA_TASK_ROOT}" \
    -r "${LAMBDA_TASK_ROOT}/requirements.txt"

COPY app.py encoder.py lambda_function.py index.html ${LAMBDA_TASK_ROOT}/
COPY models/tokenizer.json models/model.onnx ${LAMBDA_TASK_ROOT}/models/

CMD ["lambda_function.lambda_handler"]