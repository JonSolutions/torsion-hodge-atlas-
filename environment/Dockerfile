FROM python:3.13-slim-bookworm
RUN pip install --no-cache-dir numpy==2.3.3 sympy==1.14.0
WORKDIR /app
COPY solver.py /app/solver.py
COPY data/ /app/data/
RUN chmod 755 /app/solver.py
