# In macOS Terminal (zsh), run `source ./scripts/load_openai_key.sh`.
# Do not run it as `./scripts/load_openai_key.sh`; that starts a separate
# process, so its environment changes won't carry back to your terminal.
read -s "OPENAI_API_KEY?OpenAI API key: "
echo
export OPENAI_API_KEY