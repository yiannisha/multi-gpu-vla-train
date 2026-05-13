.PHONY: setup inspect convert validate train

setup:
	uv python install 3.12
	uv sync

inspect:
	uv run coffee-inspect open_coffee_machine

convert:
	./scripts/convert_open_coffee_machine.sh --overwrite

validate:
	uv run coffee-validate --repo-id local/open_coffee_machine --root data/lerobot/open_coffee_machine

train:
	./scripts/train_pi05_multigpu.sh
