#!/usr/bin/env bash
# Shared helpers. Source from Bash; do not execute directly.

remote_scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PYSTK_REMOTE_CONFIG:-$remote_scripts_dir/remote_config.sh}"

# POSIX shell quoting for the remote login shell and tmux command string.
shell_quote() {
	local value="$1"
	printf "'"
	while [[ "$value" == *"'"* ]]; do
		printf '%s' "${value%%\'*}" "'\\''"
		value="${value#*\'}"
	done
	printf "%s'" "$value"
}
quote_command() {
	local argument
	for argument in "$@"; do
		shell_quote "$argument"
		printf ' '
	done
}
run_name() {
	printf '%s-lr%s-seed%s' "$experiment_name" "${2//./p}" "$1"
}
validate_config() {
	if [[ ${#machines[@]} -eq 0 || ${#machines[@]} -ne ${#seeds[@]} || ${#machines[@]} -ne ${#learning_rates[@]} ]]; then
		echo "Error: provide one seed and learning rate for each machine." >&2
		return 1
	fi
	if [[ ! "$experiment_name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
		echo "Error: experiment_name may contain letters, digits, underscores and hyphens." >&2
		return 1
	fi
	local i j
	for i in "${!machines[@]}"; do
		if [[ -z "${machines[$i]}" || "${machines[$i]}" == -* || ! "${seeds[$i]}" =~ ^[0-9]+$ || ! "${learning_rates[$i]}" =~ ^0\.[0-9]*[1-9][0-9]*$ ]]; then
			echo "Error: invalid machine, seed or learning rate at index $i." >&2
			return 1
		fi
		for ((j = 0; j < i; j++)); do
			if [[ "${seeds[$i]}" == "${seeds[$j]}" && "${learning_rates[$i]}" == "${learning_rates[$j]}" ]]; then
                if declare -p reward_variants >/dev/null 2>&1 && [[ "${reward_variants[$i]}" != "${reward_variants[$j]}" ]]; then
                    : # Separate reward identities may share a seed/rate pair.
                else
                    echo "Error: duplicate seed/rate pair would share an output directory." >&2
                    return 1
                fi
			fi
			if [[ "${machines[$i]}" == "${machines[$j]}" ]]; then
				echo "Error: this sweep expects one run per machine." >&2
				return 1
			fi
		done
	done
}
