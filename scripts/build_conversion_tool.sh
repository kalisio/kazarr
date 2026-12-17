#!/usr/bin/env bash
set -euo pipefail
# set -x

THIS_FILE=$(readlink -f "${BASH_SOURCE[0]}")
THIS_DIR=$(dirname "$THIS_FILE")
ROOT_DIR=$(dirname "$THIS_DIR")
WORKSPACE_DIR="$(dirname "$ROOT_DIR")"
PROJECT_DIR="$ROOT_DIR/conversion_tool"

. "$THIS_DIR/kash/kash.sh"

## Parse options
##

PUBLISH=false
CI_STEP_NAME="Build conversion tool"
while getopts "pr:" option; do
    case $option in
        p) # publish app
            PUBLISH=true
            ;;
        r) # report outcome to slack
            CI_STEP_NAME=$OPTARG
            load_env_files "$WORKSPACE_DIR/development/common/SLACK_WEBHOOK_SERVICES.enc.env"
            trap 'slack_ci_report "$ROOT_DIR" "$CI_STEP_NAME" "$?" "$SLACK_WEBHOOK_SERVICES"' EXIT
            ;;
        *)
            ;;
    esac
done

## Init workspace
##

NAME=$(get_toml_value "$PROJECT_DIR/pyproject.toml" 'project.name')
VERSION=$(get_toml_value "$PROJECT_DIR/pyproject.toml" 'project.version')
GIT_TAG=$(get_git_tag "$ROOT_DIR")

echo "About to build $NAME v$VERSION ..."

load_env_files "$WORKSPACE_DIR/development/common/kalisio_dockerhub.enc.env"

## Build container
##

IMAGE_NAME="$KALISIO_DOCKERHUB_URL/kalisio/$NAME"
# Image tags: 'dev' on master, 'dev-<custom>' on other branches, '<version>' on
# release tags, plus 'latest' for the highest stable release.
IMAGE_TAG=dev
if [[ -n "$GIT_TAG" ]]; then
    IMAGE_TAG=$VERSION
else
    GIT_BRANCH=$(get_git_branch "$ROOT_DIR")
    if [ -n "$GIT_BRANCH" ] && [ "$GIT_BRANCH" != "master" ]; then
        CUSTOM=$(get_custom_from_git_ref "$GIT_BRANCH")
        [ -z "$CUSTOM" ] && CUSTOM="${GIT_BRANCH//\//-}"
        IMAGE_TAG="dev-$CUSTOM"
    fi
fi

begin_group "Building container $IMAGE_NAME:$IMAGE_TAG ..."

decrypt_stdout "$WORKSPACE_DIR/development/common/KALISIO_DOCKERHUB_PASSWORD.enc.value" | docker login --username "$KALISIO_DOCKERHUB_USERNAME" --password-stdin "$KALISIO_DOCKERHUB_URL"
# DOCKER_BUILDKIT is here to be able to use Dockerfile specific dockerginore (app.Dockerfile.dockerignore)
DOCKER_BUILDKIT=1 docker build \
    -t "$IMAGE_NAME:$IMAGE_TAG" \
    "$PROJECT_DIR"

if [ "$PUBLISH" = true ]; then
    docker push "$IMAGE_NAME:$IMAGE_TAG"
    if [[ -n "$GIT_TAG" ]] && is_latest_release "$ROOT_DIR" "$VERSION" "v"; then
        docker tag "$IMAGE_NAME:$IMAGE_TAG" "$IMAGE_NAME:latest"
        docker push "$IMAGE_NAME:latest"
    fi
fi

docker logout "$KALISIO_DOCKERHUB_URL"

end_group "Building container $IMAGE_NAME:$IMAGE_TAG ..."
