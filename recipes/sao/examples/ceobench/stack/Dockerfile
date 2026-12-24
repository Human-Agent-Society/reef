# The reef image with the docker command and its Compose plugin. Reef runs each round of the recipe with them, on the
# host's Docker, whose socket docker-compose.yaml mounts.
ARG REEF_IMAGE=reef
FROM docker:28-cli AS docker-cli

FROM ${REEF_IMAGE}
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker-cli /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins
RUN docker compose version
