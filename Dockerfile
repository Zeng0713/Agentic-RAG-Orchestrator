FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.org/simple

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 先安装依赖，充分利用 Docker 构建层缓存
COPY requirements.txt ./
RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r requirements.txt

# 仅复制运行时必需代码、主题配置、静态资源与内置知识库
COPY api ./api
COPY src ./src
COPY assets ./assets
COPY .streamlit ./.streamlit
COPY data/documents ./data/documents
COPY app.py rag_qa.py agent_qa.py ./

# 使用非 root 用户运行，并预先创建挂载目录以保持卷属主一致
RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup appuser \
    && mkdir -p /app/chroma_db /app/data/uploads \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
