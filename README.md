# GitHub AI Agent

An agentic GitHub workflow assistant built with LangGraph and MCP that can inspect repositories, reason through coding tasks, use GitHub tools, and verify its own outputs before taking action.

This project is designed to go beyond a simple chatbot or single-step tool caller. It demonstrates multi-step agent orchestration, tool-augmented reasoning, and verification-driven execution for real GitHub engineering workflows.

## Why this project

Most AI coding demos stop at answering questions or generating code snippets.

This project focuses on a more useful problem: helping an AI agent work through real GitHub tasks such as understanding code, planning changes, editing files, and supporting engineering workflows with tool access and verification loops.

It is especially relevant to teams building:
- AI coding agents
- MCP-based tool ecosystems
- agent reliability systems
- developer workflow automation

## What it does

The agent can:

- Connect to GitHub-related tools through MCP
- Inspect repositories and read relevant files
- Reason through multi-step coding tasks with LangGraph
- Plan and execute tool calls instead of relying on one-shot prompting
- Verify intermediate or final outputs before returning results
- Support agentic workflows such as code understanding, issue-oriented exploration, and implementation planning

## Core ideas

### 1. LangGraph-based orchestration
The project uses a graph-based agent workflow rather than a linear prompt chain. This makes it easier to support routing, retries, validation, and structured multi-step execution.

### 2. MCP tool usage
Instead of hardcoding every capability directly into the model loop, the agent can work with external tools exposed through MCP. This makes the system more modular and closer to real agent infrastructure.

### 3. Verification loop
A major focus of the project is reliability. The agent does not just generate an answer and stop — it can review, validate, and retry when necessary. This is useful for engineering tasks where correctness matters more than style.

## Example workflow

A typical flow looks like this:

1. User gives the agent a GitHub-related task
2. The agent analyzes the request
3. The agent decides which tools it needs
4. It calls GitHub/MCP tools to inspect code or gather information
5. It reasons over the results and forms a plan
6. A verifier checks whether the output is good enough
7. The final result is returned to the user

Example tasks:
- "Inspect this repo and explain how authentication works"
- "Look at this issue and suggest the files likely involved"
- "Plan the changes needed to add a feature"
- "Review whether the proposed implementation is complete"

## Tech stack

- Python
- LangGraph
- LangChain ecosystem
- MCP (Model Context Protocol)
- GitHub tooling
- LLM-based reasoning and verification

## What makes it interesting

This is not just a wrapper around an LLM API.

What makes the project technically interesting:
- Multi-step graph-based execution instead of simple prompting
- Tool-augmented reasoning through MCP
- Real GitHub workflow orientation
- Verification and retry loops for higher reliability
- Architecture that can be extended into agent infrastructure

## Use cases

This project is useful as a foundation for:
- GitHub issue-solving agents
- repository understanding assistants
- AI developer tooling experiments
- coding agent reliability research
- MCP-based workflow automation systems

## Future improvements

Planned or natural next extensions include:
- repository-level context retrieval / RAG
- exposing the agent itself as an MCP server
- persistent memory across sessions
- evaluation benchmarks for agent success/failure
- automated PR generation workflows
- richer observability for agent decisions and tool traces

## Setup

### Configure environment variables

Create a `.env` file and add the required API keys and configuration values.

Example:

```env
GROQ_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
GITHUB_TOKEN=your_github_token_here
```


### 5. Run the project

```bash
python main.py
```

## Demo

- Demo video: [https://x.com/seemslikekush/status/2073474079202697217?s=20]


## Who this is for

This project is especially relevant for:
- teams building coding agents
- startups working on agent tooling or infrastructure
- developers exploring LangGraph + MCP patterns
- anyone interested in more reliable AI-assisted software workflows

## Author

Kush Agarwal

- GitHub: [https://github.com/kushagarwal2910-lang](https://github.com/kushagarwal2910-lang)
- Portfolio: [https://kushagarwal.vercel.app]
- LinkedIn: [https://linkedin.com/in/kush-agarwal-002333382]

## Notes

This project is part of my broader work in AI agents, LangGraph orchestration, MCP-based tooling, and practical developer-focused GenAI systems.
