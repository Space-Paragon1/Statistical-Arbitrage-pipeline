# One image for research runs and the live job.
#
#   docker build -t sarb .
#   docker run --rm -v "$PWD/data:/work/data" -v "$PWD/state:/work/state" sarb live run --broker sim
#   docker run --rm -v "$PWD/data:/work/data" -v "$PWD/reports:/work/reports" sarb pca
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[viz,ml]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels "stat-arb-research-pipeline[viz,ml]" \
    && rm -rf /wheels \
    && useradd --create-home --uid 1000 sarb
USER sarb
WORKDIR /work
ENTRYPOINT ["sarb"]
CMD ["--help"]
