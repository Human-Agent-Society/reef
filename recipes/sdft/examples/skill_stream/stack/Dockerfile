# The stack's image: the Reef GPU image with the Docker command line and its Compose and Buildx plugins. Reef starts
# each round of the recipe with them, on the host's Docker (docker-compose.yaml mounts its socket).
ARG REEF_IMAGE=reef
FROM docker:28-cli AS docker
FROM ${REEF_IMAGE}
COPY --from=docker /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins
