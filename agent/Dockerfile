# Agent image. Build from the repo root:
#   docker build -f agent/Dockerfile -t warpspan-agent .
FROM golang:1.26 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY agent ./agent
COPY cmd/warpspan ./cmd/warpspan
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/warpspan ./cmd/warpspan

# The Perfetto UI (Apache 2.0) the timeline view runs in, pinned and checked.
FROM alpine:3.22 AS ui
ARG PERFETTO_VERSION=v59.1
ARG PERFETTO_UI_SHA256=df4433f5d8d98d2c490249870944c819ff85206f61e55e5983bbcc2338c83904
RUN wget -qO /ui.zip "https://github.com/google/perfetto/releases/download/${PERFETTO_VERSION}/perfetto-ui.zip" \
 && echo "${PERFETTO_UI_SHA256}  /ui.zip" | sha256sum -c - \
 && mkdir /ui && unzip -q /ui.zip -d /ui

FROM gcr.io/distroless/static-debian12
COPY --from=build /out/warpspan /warpspan
COPY --from=ui /ui /usr/share/warpspan/perfetto-ui
ENTRYPOINT ["/warpspan"]
