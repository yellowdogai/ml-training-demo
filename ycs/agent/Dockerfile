# The YellowDog agent, as a container image for the YCS cluster: the same package
# the agent installer puts on VMs, from YellowDog's public Nexus repository.
#
#   docker build --build-arg AGENT_VERSION=20.5.3 -t yellowdogco/agent-public:20.5.3 ycs/agent
#
# The image holds no token, URL or configuration of anyone's: the deployment
# configure_ycs.py applies mounts application.yaml into /opt/yellowdog/agent,
# adds pod-run and kubectl, and gives the worker pool token from a Kubernetes Secret.
FROM ubuntu:24.04 AS package
ARG AGENT_VERSION
RUN test -n "$AGENT_VERSION" || { echo "--build-arg AGENT_VERSION=... is required" >&2; exit 1; }
RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends ca-certificates curl \
 && curl -fLsS --retry 5 -o /agent.deb \
    "https://nexus.yellowdog.tech/repository/raw-public/agent/deb/amd64/yd-agent_${AGENT_VERSION}_amd64.deb" \
 && dpkg-deb -x /agent.deb /package

FROM ubuntu:24.04
ARG AGENT_VERSION
LABEL org.opencontainers.image.title="YellowDog agent" org.opencontainers.image.version="${AGENT_VERSION}"
# ca-certificates for the platform's TLS; the rest pod-run needs (sh, sha1sum,
# base64, sed) is in the base image.
RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# Root owns the agent's files, and the agent runs as yd-agent, which can't change them.
COPY --from=package --chown=0:0 /package/opt/yellowdog/agent /opt/yellowdog/agent
RUN useradd --system --uid 10001 --user-group --home-dir /var/opt/yellowdog/agent \
      --shell /usr/sbin/nologin yd-agent \
 && mkdir -p /var/opt/yellowdog/agent/data/actions /var/opt/yellowdog/agent/data/workers \
 && chown -R yd-agent:yd-agent /var/opt/yellowdog/agent
# What the package's start.sh does, but with Java as the container's first process,
# so Kubernetes stopping the pod stops the agent cleanly and it deregisters its node.
# Run from a shell, the agent never got the signal, and its node stayed registered
# after the pod was gone.
ENV YD_AGENT_HOME=/opt/yellowdog/agent \
    YD_AGENT_DATA=/var/opt/yellowdog/agent/data \
    PATH=/opt/yellowdog/agent/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
USER 10001:10001
WORKDIR /opt/yellowdog/agent
ENTRYPOINT ["/opt/yellowdog/agent/jre/bin/java", "-jar", "/opt/yellowdog/agent/agent.jar"]
