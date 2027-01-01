# Stratum

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/Agent%20interface-MCP-6B4FBB)](https://modelcontextprotocol.io/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Local-first](https://img.shields.io/badge/data-local--first-2E8B57)](docs/reference.md#privacy-and-storage)

**Catch the mistakes that make a model look better than it is, and see why.**

Point Stratum at a CSV. It finds the common traps (columns that give away the
answer, dates split at random, IDs, rare outcomes), explains them in plain
language, and trains a model with an honest test. Use it from the terminal or
let an AI agent drive it. Your data stays on your computer unless you turn on an
[external integration](docs/reference.md#optional-llm-tools).

It is for analysts and developers who are not machine learning experts, and for
students learning how models go wrong.

## Install

You need Git and Python 3.12 or newer.

```bash
git clone https://github.com/VedMakes/Stratum.git
cd Stratum
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[stratum]"
```

## Your First Model

**1. Inspect the data.** Name the file and the column you want to predict:

```bash
stratum inspect examples/churn.csv --target churn
```

```text
Main risk: `support_calls` tracks `churn` suspiciously closely.
  Why it matters: If it is only known after the outcome, the model scores well here and fails in real use.

Question for you: Do you know `support_calls` at the moment you need the prediction?

Next:
  stratum train examples/churn.csv --target churn --exclude-feature support_calls
```

**2. Run the command it suggests.** You get the score next to a simple guess,
reasons to be careful, and the next commands with their IDs filled in:

```text
Result: Better than guessing.
  Tested on 80 rows the model did not train on.
  accuracy (share of rows it gets right; higher is better): model 0.775, simple guess 0.650.
```

**3. Use the result.** Those commands check the model on more labeled rows,
write a report, score new rows, or export a Python script that repeats the same
split and training.

The example has 400 made-up customers, so its scores mean nothing beyond the demo.

## Learn The Traps

`stratum learn` lists five common mistakes. Each lesson takes a few seconds and
measures the damage on made-up data:

```bash
stratum learn groups
```

```text
Predict illness for 60 patients with 10 visits each. Nothing measured here is related to the illness.

Does it work for a new `patient`?
  Same `patient` can be in training and test  0.977
  Every tested `patient` is new               0.437
```

To measure the traps in your own file, use
`stratum learn YOUR_DATA.csv --target COLUMN`.

## Use It With An AI Agent

Add this to your MCP client's configuration, then restart the client:

```json
{
  "mcpServers": {
    "stratum": {
      "command": "/full/path/to/Stratum/.venv/bin/stratum-mcp"
    }
  }
}
```

On Windows the path ends in `.venv\\Scripts\\stratum-mcp.exe`. Then ask:

> Use Stratum to inspect `/full/path/to/examples/churn.csv`. What could make a
> model of `churn` misleading? Do not train anything yet.

You do not need to know the tool names. The agent asks you when a choice needs
your knowledge of the data. What it reads through the tools goes to your agent's
provider; see [privacy](docs/reference.md#privacy-and-storage).

## More

- [All commands and MCP tools](docs/reference.md#agent-workflow)
- [Optional models and integrations](docs/reference.md#install)
- [Use it from Python](docs/reference.md#use-it-from-python)
- [Privacy and storage](docs/reference.md#privacy-and-storage)
- [Running the tests](docs/reference.md#testing)

## License

[Apache-2.0](LICENSE)
