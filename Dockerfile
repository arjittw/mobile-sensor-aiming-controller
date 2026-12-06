FROM node:22-bookworm-slim AS web-build

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY index.html vite.config.ts tsconfig.json ./
COPY src ./src
RUN npm run build

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    aiohttp \
    cryptography \
    numpy \
    opencv-contrib-python-headless

WORKDIR /app
COPY server ./server
COPY --from=web-build /app/dist ./dist

WORKDIR /app/server
EXPOSE 8443

CMD ["python", "main.py", "--no-gui"]
