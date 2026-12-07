FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JAX_PLATFORMS=cpu \
    CPPGRAD_PARAMS=/usr/local/share/cppgrad/params

# libgomp is required by the PySCF binary wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cppgrad

COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY cppgrad ./cppgrad
COPY params ./params
COPY docs/INSTALL_AND_PERFORMANCE.md ./docs/INSTALL_AND_PERFORMANCE.md
COPY tests ./tests
COPY scripts/run_m2.py ./scripts/run_m2.py

RUN python -m pip install --upgrade pip \
    && python -m pip install "numpy>=1.23" "scipy>=1.9" "jax>=0.4.20" "pyscf>=2.4" \
    && python -m pip install . \
    && python -m pip install "pytest>=7"

# Smoke test: import the three dependencies and load a parameter file.
RUN python -c "import jax, pyscf, os; from cppgrad.params import load_cpp_params; \
p = load_cpp_params(os.path.join(os.environ['CPPGRAD_PARAMS'], 'Ca_CPP.json'), 'Ca'); \
print('cppgrad smoke test:', p['element'], p['alpha'])"

CMD ["python", "-c", "import cppgrad, jax, pyscf; print('cppgrad 0.1.0 | pyscf', pyscf.__version__, '| jax', jax.__version__)"]
