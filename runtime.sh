# Local dependency cache, shared by all launchers. Never copy third-party checkouts into Git.
export HANDS_FREE_DEPS="${HANDS_FREE_DEPS:-$HOME/.cache/hands-free/v1}"
export PYTHONPATH="$HANDS_FREE_DEPS/kinglet-training:$HANDS_FREE_DEPS/opendive:$PWD"
