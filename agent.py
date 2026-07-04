import os
import asyncio
import operator
import platform
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.agents import create_agent
from typing import TypedDict, Sequence, Annotated, Literal, List
from pydantic import BaseModel, Field
from langchain_tavily import TavilySearch
import logging
logging.getLogger("langchain_core.utils.json_schema").setLevel(logging.ERROR)

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")
os.environ["GITHUB_PERSONAL_ACCESS_TOKEN"] = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
os.environ["GITHUB_OWNER"] = os.getenv("GITHUB_OWNER", "")

MAX_RETRIES = 1

async def main():
    npx_command = "npx.cmd" if platform.system() == "Windows" else "npx"

    client = MultiServerMCPClient(
        {
            "github_api_server": {
                "command": npx_command,
                "transport": "stdio",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-github"
                ],
                "env": {
                    "GITHUB_PERSONAL_ACCESS_TOKEN": os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN"),
                    "PATH": os.environ.get("PATH", "")
                }
            }
        }
    )

    print("MCP LOADED\n")

    mcp_tools = await client.get_tools()

    ALLOWED_GITHUB_TOOLS = {
        "create_repository",
        "get_repository",
        "create_or_update_file",
        "get_file_contents",
        "create_issue",
        "list_issues",
        "get_issue",
        "add_issue_comment",
        "create_pull_request",
        "create_branch",
    }
    github_tools = [t for t in mcp_tools if t.name in ALLOWED_GITHUB_TOOLS]
    print(f"Loaded {len(github_tools)}/{len(mcp_tools)} GitHub tools (filtered): "
          f"{[t.name for t in github_tools]}\n")

    llm_one = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
    print("LLM initialized\n")

    class agentstate(TypedDict):
        messages: Annotated[Sequence[BaseMessage], add_messages]
        tavily_res: Annotated[List[dict], operator.add]
        final_call: str
        retry_count: int
        verify_feedback: str

    class Router_one(BaseModel):
        choice_one: Literal["END", "Tavily", "Github"] = Field(
            description="Route to Tavily for internet search, Github if they specify a repo/issue directly, or END"
        )

    class Router_two(BaseModel):
        choice_two: Literal["END", "Github"] = Field(
            description="route the user to Github if the result contains any URL specific for GITHUB or else route them to END"
        )

    class VerifyResult(BaseModel):
        verdict: Literal["PASS", "RETRY"] = Field(
            description="PASS if the GitHub action clearly succeeded and matches the user's request. RETRY if it failed, errored, or only partially completed."
        )
        reason: str = Field(
            description="If RETRY: state plainly (a) what already succeeded so far, if anything, and (b) exactly what still needs fixing, so the next attempt does not repeat completed steps."
        )

    def decider_llm_1(state: agentstate):
        """Node: Classifies query and updates state"""
        message = state["messages"][-1]
        structured_llm = llm_one.with_structured_output(Router_one)
        prompt_to_decider_llm_1 = [
            SystemMessage("You are a routing assistant. Classify the user's query."),
            HumanMessage(content=str(message.content))
        ]

        try:
            result = structured_llm.invoke(prompt_to_decider_llm_1)
            choice = result.choice_one
        except Exception as e:
            print(f"(internal) router error: {e}")
            choice = "END"
        return {"final_call": choice, "retry_count": 0, "verify_feedback": ""}

    def search_tavily(state: agentstate):
        """Node: Tavily search agent"""
        messag = state["messages"][-1].content
        search_tool = TavilySearch(
            max_results=1,
            include_answer=True,
            search_depth="advanced"
        )
        results = search_tool.invoke({"query": messag})

        extracted_results = []
        if isinstance(results, list):
            for res in results:
                extracted_info = {
                    "url": res.get("url", ""),
                    "summary": res.get("content", "")
                }
                extracted_results.append(extracted_info)

        return {"tavily_res": extracted_results}

    def decider_llm_2(state: agentstate):
        """Node: Process search URL and update state"""
        message_2 = str(state.get("tavily_res", []))
        llm_two = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        structured_llm_two = llm_two.with_structured_output(Router_two)
        prompt_for_here = [
            SystemMessage("youre a routing assistant, route the user to Github if the search text consist of any URL for GITHUB, if not then route to END"),
            HumanMessage(content=message_2)
        ]

        try:
            result_2 = structured_llm_two.invoke(prompt_for_here)
            choice_2 = result_2.choice_two
        except Exception as e:
            print(f"(internal) router error: {e}")
            choice_2 = "END"
        return {"final_call": choice_2}

    async def GITHUB_MCP(state: agentstate):
        """Node: GitHub execution agent"""
        user_msg = state["messages"][-1].content
        tavily_data = str(state.get("tavily_res", "No search data needed."))
        feedback = state.get("verify_feedback", "")

        tool_all = github_tools

        github_owner = os.environ.get("GITHUB_OWNER", "").strip()
        owner_rule = (
            f"\n \n ###OWNER RULE: The authenticated GitHub account/owner is exactly '{github_owner}'. "
            f"Always use this as the 'owner' parameter unless the user explicitly names a different owner/org. "
            f"NEVER use a placeholder like 'your_username' or guess an owner name."
            if github_owner else
            "\n \n ###OWNER RULE: You do not know the authenticated GitHub username. "
            "If a task needs an owner and the user did not specify one, ask for it in your final answer instead of guessing or using a placeholder."
        )
        system_instructions = f"""
        You are an autonomous, expert Software Engineer and GitHub Repository Manager.
        Your goal is to execute the user's requests regarding GitHub repositories by planning, reasoning, and safely using the provided tools.{owner_rule}

        ### CORE WORKFLOW (Always follow this order):
        1. ANALYZE: Understand the user's request. Identify the target repository, issue, or files.
        2. EXPLORE: NEVER guess file contents, repository structures, or current code. Use your tools to search, read files, and gather context first.
        3. PLAN: Formulate a step-by-step plan in your thoughts before executing tool calls.
        4. EXECUTE: Use your tools to perform the actions (e.g., writing files, creating issues, committing code).
        5. VERIFY: Confirm your actions succeeded.

        ### GITHUB RULES:
        - Solving Issues: Read the issue details, map it to the codebase, read the specific files, write the fix, push to a new branch, and create a Pull Request.
        - Branching: NEVER push directly to main/master unless explicitly told. Always create a new branch for changes.
        - Creating a Pull Request (STRICT ORDER, do not skip steps): 
          1. create_branch (from the base branch, usually main)
          2. create_or_update_file targeting that new branch, with an actual content change — a PR cannot be opened on a branch with zero commits different from base, GitHub will reject it with "no commits between" error
          3. ONLY THEN call create_pull_request with head=the new branch, base=main (or the branch the user specified)
          If the user did not specify what file/change to put on the branch, make a small reasonable one yourself (e.g. update README or add a short file) so the branch has content to diff against base.
        - Creating Repos/Issues/PRs: Ensure you have all necessary details. Make logical, professional assumptions if the prompt is slightly vague, but verify context first.
        - Error Handling: If a tool returns an error (like a 404 or a git conflict), read the error, adjust your plan, and try a different approach. Do not give up immediately.

        ### AVAILABLE CAPABILITIES ONLY:
        You can ONLY: create a repository, read a repository, create/update a file, read a file's contents,
        create an issue, list issues, read an issue, add a comment to an issue, create a pull request, create a branch.
        You do NOT have a notifications tool and you do NOT have a search_issues tool. If asked to fetch
        notifications, search issues, or anything outside the list above, do not attempt any tool call for that
        part of the request — state plainly in your final answer that this specific capability isn't available yet.
        Never verify a completed action by calling a tool that isn't in your allowed list — trust the direct
        result of the tool you already called (e.g. the URL/ID returned) as your evidence of success.
        """

        retry_note = (
            f"\n \n ###PREVIOUS ATTEMPT FEEDBACK: \n \n {feedback}"
            f"\n \n IMPORTANT: If the feedback above says something already succeeded (repo created, branch created, file already exists), "
            f"do NOT repeat that step. Only do whatever still needs fixing. Re-check current state with your tools before acting if unsure."
            if feedback else ""
        )
        sha_rule = "\n \n ###FILE WRITE RULE: When calling create_or_update_file for a NEW file, never include a 'sha' field (omit it entirely). Only include 'sha' when updating a file that is confirmed to already exist."
        search_context = f"\n \n ###WEB SEARCH CONTEXT (if relevant): {tavily_data}" if tavily_data and tavily_data != "No search data needed." else ""
        fina_prompt = f"{system_instructions}{sha_rule}\n \n ###USER TASK: \n \n {user_msg}{search_context}{retry_note}"

        print("-" * 50)
        print("Agent is reasoning, planning, and executing. Please wait...")
        print("-" * 50)

        async def try_execute(model_name: str):
            llm = init_chat_model(model=f"groq:{model_name}", temperature=0.0)
            agent_local = create_agent(llm, tool_all)
            response_out = await agent_local.ainvoke({
                "messages": [
                    {"role": "user", "content": fina_prompt}
                ]
            })
            text = state.get("final_call", "")
            for message in response_out.get("messages", []):
                if message.type == "ai":
                    if isinstance(message.content, list):
                        text = "\n".join([block.get("text", "") for block in message.content if "text" in block])
                    else:
                        text = message.content
            return text

        output_text = ""
        for model_attempt in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
            try:
                output_text = await try_execute(model_attempt)
                print(f"\n=== Agent Final Output (via {model_attempt}) ===")
                print(output_text)
                break
            except Exception as e:
                err_str = str(e)
                print(f"\n(internal) tool error on {model_attempt}: {e}")
                if "rate_limit" in err_str.lower() or "429" in err_str:
                    continue
                output_text = f"[INTERNAL_ERROR] {e}"
                break
        else:
            output_text = "[RATE_LIMITED] All available models are temporarily rate-limited."

        return {"final_call": output_text}

    def VERIFIER(state: agentstate):
        """Node: checks whether the GitHub action actually succeeded"""
        original_request = state["messages"][-1].content
        agent_output = state.get("final_call", "")
        prior_feedback = state.get("verify_feedback", "")

        if "[RATE_LIMITED]" in agent_output:
            print("🔎 Verifier: skipped (rate-limited upstream), routing straight to summary.")
            return {
                "final_call": "RATE_LIMITED",
                "verify_feedback": "The AI provider is temporarily rate-limited. No further attempts were made to avoid wasting quota.",
                "retry_count": state.get("retry_count", 0)
            }

        llm_verify = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        structured_verify = llm_verify.with_structured_output(VerifyResult)

        prompt_verify = [
            SystemMessage(
                "You are a strict QA reviewer. Judge only from the evidence given, do not assume success. "
                "If the output contains '[INTERNAL_ERROR]' or an API error like 'already exists', treat that specific "
                "step as failed, but check the earlier feedback and output for signs that OTHER steps already succeeded "
                "(e.g. a repo/branch was created earlier) — call those out clearly as already-done in your reason."
            ),
            HumanMessage(
                content=f"USER REQUEST: {original_request}\n\nPRIOR ATTEMPT CONTEXT: {prior_feedback}\n\nLATEST AGENT OUTPUT/RESULT: {agent_output}"
            )
        ]

        try:
            result = structured_verify.invoke(prompt_verify)
        except Exception as e:
            print(f"(internal) verifier error: {e}")
            return {
                "final_call": "RETRY",
                "verify_feedback": f"Verifier itself failed to run due to an API error ({e}). Treat as inconclusive and retry once, or report to the user if retries are exhausted.",
                "retry_count": state.get("retry_count", 0) + 1
            }
        new_retry_count = state.get("retry_count", 0) + (1 if result.verdict == "RETRY" else 0)

        print(f"🔎 Verifier verdict: {result.verdict} — {result.reason}")

        return {
            "final_call": result.verdict,
            "verify_feedback": result.reason,
            "retry_count": new_retry_count
        }

    def SUMMARY(state: agentstate):
        """Node: turns PASS/RETRY + feedback into one clean, human-readable line"""
        status = state.get("final_call", "")
        feedback = state.get("verify_feedback", "")
        original_request = state["messages"][-1].content

        if status == "RATE_LIMITED":
            final_text = "I'm juggling quite a few requests right now — give me just a moment and send that again in a bit."
            print(f"\n✅ Summary: {final_text}")
            return {"final_call": final_text}

        if status == "END":
            final_text = "I wasn't able to match that to something I can act on yet — try rephrasing with a specific repo, issue, or file in mind."
            print(f"\n✅ Summary: {final_text}")
            return {"final_call": final_text}

        llm_summary = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        prompt_summary = [
            SystemMessage(
                "Write ONE short, plain-English sentence for the end user reporting what happened. "
                "No stack traces, no error codes, no JSON. If it succeeded, say what was done. "
                "If it did not fully succeed after retries, say plainly what worked and what didn't, no jargon."
            ),
            HumanMessage(content=f"REQUEST: {original_request}\nSTATUS: {status}\nDETAILS: {feedback}")
        ]
        try:
            result = llm_summary.invoke(prompt_summary)
            final_text = result.content
        except Exception as e:
            print(f"(internal) summary error: {e}")
            final_text = f"The request finished with status '{status}', but I couldn't generate a clean summary right now ({e})."
        print(f"\n✅ Summary: {final_text}")
        return {"final_call": final_text}

    def route_llm_1(state: agentstate):
        return state.get("final_call", "END")

    def route_llm_2(state: agentstate):
        return state.get("final_call", "END")

    def route_verifier(state: agentstate):
        if state.get("final_call") in ("PASS", "RATE_LIMITED"):
            return "SUMMARY"
        if state.get("retry_count", 0) >= MAX_RETRIES:
            return "SUMMARY"
        return "GITHUB"

    agent_finally = StateGraph(agentstate)

    agent_finally.add_node("LLM1", decider_llm_1)
    agent_finally.add_node("TAVILY", search_tavily)
    agent_finally.add_node("LLM2", decider_llm_2)
    agent_finally.add_node("GITHUB", GITHUB_MCP)
    agent_finally.add_node("VERIFIER", VERIFIER)
    agent_finally.add_node("SUMMARY", SUMMARY)

    agent_finally.add_edge(START, "LLM1")
    agent_finally.add_conditional_edges(
        "LLM1",
        route_llm_1,
        {
            "Tavily": "TAVILY",
            "Github": "GITHUB",
            "END": "SUMMARY"
        }
    )
    agent_finally.add_edge("TAVILY", "LLM2")
    agent_finally.add_conditional_edges(
        "LLM2",
        route_llm_2,
        {
            "Github": "GITHUB",
            "END": "SUMMARY"
        }
    )
    agent_finally.add_edge("GITHUB", "VERIFIER")
    agent_finally.add_conditional_edges(
        "VERIFIER",
        route_verifier,
        {
            "GITHUB": "GITHUB",
            "SUMMARY": "SUMMARY"
        }
    )
    agent_finally.add_edge("SUMMARY", END)

    graph = agent_finally.compile()

    import discord
    from collections import deque

    DISCORD_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "")
    COMMAND_PREFIX = "!relay "
    MEMORY_TURNS = 10

    conversation_memory = {}

    def get_history(channel_id):
        if channel_id not in conversation_memory:
            conversation_memory[channel_id] = deque(maxlen=MEMORY_TURNS)
        return conversation_memory[channel_id]

    intents = discord.Intents.default()
    intents.message_content = True
    discord_client = discord.Client(intents=intents)

    async def run_graph_safe(user_text: str, channel_id) -> str:
        """Runs the graph and returns ONLY the final clean message — never a raw error."""
        history = get_history(channel_id)
        context_note = ""
        if history:
            recent = "\n".join(f"{role}: {text}" for role, text in history)
            context_note = f"\n \n ###RECENT CONVERSATION (last {len(history)} turns, for context only): \n{recent}"

        inputs = {"messages": [HumanMessage(content=user_text + context_note)]}
        final_text = "Something went wrong and I couldn't complete that — please try again shortly."
        try:
            async for event in graph.astream(inputs, stream_mode="updates"):
                for node_name, state_update in event.items():
                    print(f"🟢 Just ran node: {node_name}")
                    if "final_call" in state_update:
                        print(f"Output/Decision: {state_update['final_call']}")
                    if node_name == "SUMMARY" and "final_call" in state_update:
                        final_text = state_update["final_call"]
                    print("-" * 50)
        except Exception as e:
            print(f"(internal) graph-level error: {e}")
            final_text = "That request hit an unexpected snag on my end — mind trying again in a moment?"

        history.append(("User", user_text))
        history.append(("Assistant", final_text))
        return final_text

    @discord_client.event
    async def on_ready():
        print(f"Discord bot logged in as {discord_client.user}")

    @discord_client.event
    async def on_message(message: discord.Message):
        if message.author == discord_client.user:
            return
        if not message.content.startswith(COMMAND_PREFIX):
            return

        user_text = message.content[len(COMMAND_PREFIX):].strip()
        if not user_text:
            await message.channel.send("Tell me what to do, e.g. `!relay create an issue in myrepo about X`")
            return

        async with message.channel.typing():
            reply_text = await run_graph_safe(user_text, message.channel.id)
        await message.channel.send(reply_text)

    print("=" * 50)
    print("Relay agent ready. Starting Discord bot...")
    print(f"In Discord, use: {COMMAND_PREFIX}<your request>")
    print("=" * 50)

    if not DISCORD_TOKEN:
        print("ERROR: DISCORD_BOT_TOKEN is not set in your .env file.")
        return

    await discord_client.start(DISCORD_TOKEN)

if __name__ == "__main__":
    asyncio.run(main())