# MayaScan with PDAL and every dependency.
#
#   docker build -t mayascan .
#   docker run --rm -v "$PWD":/work mayascan -i /work/tile.laz --name demo --runs-dir /work/runs
#   docker run --rm -p 8501:8501 -v "$PWD/runs":/opt/mayascan/runs mayascan app
#
# Mount ~/.cache/mayascan at /root/.cache/mayascan to keep 3DEP downloads between runs.
FROM condaforge/miniforge3:latest

WORKDIR /opt/mayascan
COPY environment.yml pyproject.toml README.md LICENSE ./
COPY mayascan ./mayascan
RUN mamba env create -f environment.yml && mamba clean -afy
ENV PATH=/opt/conda/envs/mayascan/bin:$PATH
RUN pdal --version

COPY app.py maya_scan.py ./
COPY webapp ./webapp
COPY assets ./assets
COPY data/lidar/sample.laz ./data/lidar/sample.laz
COPY docker-entrypoint.sh /usr/local/bin/mayascan-entrypoint
RUN chmod +x /usr/local/bin/mayascan-entrypoint && mayascan --version

ENV MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 8501
WORKDIR /work
ENTRYPOINT ["mayascan-entrypoint"]
CMD ["--help"]
