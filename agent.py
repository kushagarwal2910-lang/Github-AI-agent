import os
import asyncio
import operator
import platform
import json
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage, ToolMessage
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.agents import create_agent
from typing import TypedDict, Sequence, Annotated, Literal, List, Optional, Dict, Any
from pydantic import BaseModel, Field
from langchain_tavily import TavilySearch
import logging
logging.getLogger("langchain_core.utils.json_schema").setLevel(logging.ERROR)

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")
os.environ["GITHUB_PERSONAL_ACCESS_TOKEN"] = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
os.environ["GITHUB_OWNER"] = os.getenv("GITHUB_OWNER", "")

MAX_RETRIES = 2
TOOL_CALL_TIMEOUT = 60

async def main():
    npx_command = "npx.cmd" if platform.system() == "Windows" else "npx"

    try:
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
    except Exception as e:
        print(f"❌ Failed to start GitHub MCP server: {e}")
        print("   Check: GITHUB_PERSONAL_ACCESS_TOKEN is valid, Node.js/npx is installed, and @modelcontextprotocol/server-github is available.")
        return

    ALLOWED_GITHUB_TOOLS = {
        "create_repository",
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

    VERIFY_TOOLS_ALLOWED = {"get_issue", "get_file_contents", "list_issues"}
    verify_tools = [t for t in github_tools if t.name in VERIFY_TOOLS_ALLOWED]

    llm_one = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
    print("LLM initialized\n")

    class agentstate(TypedDict):
        messages: Annotated[Sequence[BaseMessage], add_messages]
        tavily_res: Annotated[List[dict], operator.add]
        final_call: str
        retry_count: int
        verify_feedback: str
        conversation_context: str
        atomic_tasks: List[str]
        task_results: dict
        completed_tasks: List[str]
        failed_tasks: List[str]
        tool_call_results: List[Dict[str, Any]]

    class Router_one(BaseModel):
        choice_one: Literal["END", "Tavily", "Github", "OFF_TOPIC", "META"] = Field(
            description="Route to Tavily for internet search, Github if they specify a repo/issue/PR/file directly, OFF_TOPIC if completely unrelated to GitHub (e.g. weather, jokes, general chat), META if asking about the bot itself (who created you, what can you do, capabilities, help), or END if unclear"
        )

    class Router_two(BaseModel):
        choice_two: Literal["END", "Github", "OFF_TOPIC", "META"] = Field(
            description="route the user to Github if the search text consist of any URL for GITHUB, OFF_TOPIC if unrelated to GitHub, META if asking about the bot itself, or else route them to END"
        )

    class VerifyResult(BaseModel):
        verdict: Literal["PASS", "RETRY", "PARTIAL"] = Field(
            description="PASS if the GitHub action clearly succeeded and matches the user's request. RETRY if it failed, errored, or only partially completed. PARTIAL if some tasks succeeded but others need retry."
        )
        reason: str = Field(
            description="If RETRY: state plainly (a) what already succeeded so far, if anything, and (b) exactly what still needs fixing, so the next attempt does not repeat completed steps. If PARTIAL: list completed tasks and remaining tasks separately."
        )
        completed_tasks: List[str] = Field(default_factory=list, description="List of task descriptions that were confirmed completed")
        remaining_tasks: List[str] = Field(default_factory=list, description="List of task descriptions that still need to be done")

    class TaskList(BaseModel):
        tasks: List[str] = Field(
            description="Break the user's request into a numbered list of atomic, single-action GitHub tasks, "
                        "each completable with roughly ONE tool call (e.g. 'create repo X with description Y', "
                        "'add a README to X explaining Z', 'create an issue titled W in X'). If the request is "
                        "already a single action, return a list with just that one item, worded clearly and completely."
        )

    def decider_llm_1(state: agentstate):
        """Node: Classifies query and updates state"""
        message = state["messages"][-1]
        user_text = str(message.content).lower()

        # Fast-path: meta questions about the bot itself
        meta_keywords = ("who created", "who made", "what can you do", "capabilities", "what are you", "help", "what do you do", "list.*capabilit", "features", "commands", "how.*work", "what.*bot")
        import re
        if any(re.search(kw, user_text) for kw in meta_keywords):
            return {"final_call": "META", "retry_count": 0, "verify_feedback": ""}

        # Fast-path: if query clearly mentions GitHub terms, route directly to Github
        github_keywords = ("repo", "repository", "issue", "pr", "pull request", "branch", "commit", "file", "github", "readme")
        if any(kw in user_text for kw in github_keywords):
            return {"final_call": "Github", "retry_count": 0, "verify_feedback": ""}

        structured_llm = llm_one.with_structured_output(Router_one)
        prompt_to_decider_llm_1 = [
            SystemMessage("You are a routing assistant. Classify the user's query:\n- Github: if they mention a specific repo, issue, PR, file, branch, or GitHub action\n- Tavily: if they need web search to find GitHub-related info\n- OFF_TOPIC: if completely unrelated to GitHub (weather, jokes, general chat, coding help not involving GitHub)\n- META: if asking about the bot itself (who created you, what can you do, capabilities, help)\n- END: if unclear or ambiguous"),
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
            SystemMessage("You are a routing assistant. Classify:\n- Github: if search results contain GitHub URLs or GitHub-specific content\n- OFF_TOPIC: if results are unrelated to GitHub\n- META: if asking about the bot itself (who created you, what can you do, capabilities, help)\n- END: if unclear or no GitHub relevance"),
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
        - Creating a Repository: You do NOT have a get_repository tool, so you cannot check existence beforehand. Just call create_repository directly. If it returns an error saying the name already exists, that means the repo is already there — treat this as already done, not a failure, and continue to the rest of the task.
        - Multi-part requests: If the user's request has multiple parts (e.g. "create X, add Y, create Z"), you MUST complete ALL parts in this same turn before giving your final answer. Do not stop after only the first part succeeds — keep going through every part of the request, one tool call at a time, until all parts are done or you hit a genuine, unrecoverable error on a specific part.
        - Creating an Issue: This NEVER requires a branch. Just call create_issue directly with owner, repo, title, body. Do not create a branch for issue creation, ever.
        - Solving Issues: Read the issue details, map it to the codebase, read the specific files, write the fix, push to a new branch, and create a Pull Request.
        - Branching: NEVER push directly to main/master unless explicitly told. Always create a new branch for changes.
        - Creating a Pull Request (STRICT ORDER, do not skip steps): 
          1. create_branch (from the base branch, usually main)
          2. create_or_update_file targeting that new branch, with an actual content change — a PR cannot be opened on a branch with zero commits different from base, GitHub will reject it with "no commits between" error
          3. ONLY THEN call create_pull_request with head=the new branch, base=main (or the branch the user specified)
          If the user did not specify what file/change to put on the branch, ALWAYS create a NEW file with a unique name that's unlikely to already exist (e.g. 'ci-setup-notes.md' or a name derived from the branch name) — NEVER update README.md or any other existing file for this purpose, since existing files require a 'sha' parameter that adds unnecessary failure risk. A new file never needs a sha.
          CRITICAL: If the user says "make a small change on <branch-name>" or similar phrasing, they mean "create a new file ON that branch" — NOT update a file named after the branch. The branch name is NOT a file name. Create a file like "<branch-name>-notes.md" or "automation-change.md" on the new branch.
          CRITICAL FOR PR FLOW: When creating a PR, you MUST execute steps 1-2-3 IN ORDER in the SAME turn. After create_branch succeeds, IMMEDIATELY call create_or_update_file with the SAME branch name as the branch parameter. Do NOT wait or stop. If you create a branch but don't commit a file to it, the PR will fail with "no commits between".
        - Creating Repos/Issues/PRs: Ensure you have all necessary details. Make logical, professional assumptions if the prompt is slightly vague, but verify context first.
        - Error Handling: If a tool returns an error (like a 404 or a git conflict), read the error, adjust your plan, and try a different approach. Do not give up immediately.

        ### AVAILABLE CAPABILITIES ONLY:
        You can ONLY: create a repository, create/update a file, read a file's contents,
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
        sha_rule = "\n \n ###FILE WRITE RULE: When calling create_or_update_file for a NEW file, never include a 'sha' field (omit it entirely). Only include 'sha' when updating a file that is confirmed to already exist. \n \n ###SHA RETRY RULE: If create_or_update_file fails because a sha was required but missing (error mentions 'sha' or 'file already exists'), immediately call get_file_contents to fetch the current sha, then retry create_or_update_file with that sha included. Do not report failure — just fix and retry once."
        search_context = f"\n \n ###WEB SEARCH CONTEXT (if relevant): {tavily_data}" if tavily_data and tavily_data != "No search data needed." else ""
        history_context = state.get("conversation_context", "")
        history_rule = (
            f"\n \n ###PAST CONVERSATION (for reference ONLY — e.g. resolving 'that repo' or 'that issue'. "
            f"Do NOT re-report, repeat, or act on outcomes from these past turns. Only ever act on and respond to "
            f"the CURRENT TASK below):{history_context}"
            if history_context else ""
        )

        # Step 1: split the request into atomic, single-action tasks — but on a RETRY, reuse the
        # exact same split from the first attempt instead of re-splitting, so we know which specific
        # tasks already succeeded and never re-run them.
        is_retry = bool(feedback)
        stored_tasks = state.get("atomic_tasks", [])
        stored_results = dict(state.get("task_results", {}))
        
        # Get completed and failed tasks from verifier (for partial success handling)
        completed_tasks = state.get("completed_tasks", [])
        failed_tasks = state.get("failed_tasks", [])
        is_partial_retry = bool(completed_tasks or failed_tasks)

        if (is_retry or is_partial_retry) and stored_tasks:
            atomic_tasks = stored_tasks
        else:
            atomic_tasks = [user_msg]
            try:
                llm_split = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
                structured_split = llm_split.with_structured_output(TaskList)
                split_prompt = [
                    SystemMessage(
                        "Break the user's GitHub request into atomic, single-action steps. "
                        "Preserve all details (names, descriptions, content) needed for each step to be executed independently.\n"
                        "Use descriptive placeholders ONLY in examples — never in output.\n"
                        "Examples: 'create repo <repo-name> with description <desc>', "
                        "'add a README to <repo-name> explaining <topic>', "
                        "'create an issue titled <issue-title> in <repo-name>', "
                        "'add comment <comment-text> to issue #<issue-number> in <repo-name>'.\n"
                        "IMPORTANT: If the user says 'make a small change on <branch-name>' or similar, "
                        "they mean CREATE A NEW FILE on that branch (e.g. '<branch-name>-notes.md') — "
                        "this is ONE atomic task: 'create a new file called <branch-name>-notes.md on branch <branch-name> in <repo-name>'. "
                        "Do NOT split this into separate 'create file' and 'add description' tasks.\n"
                        "The branch name is NOT a file name.\n"
                        "If the request references prior context (e.g. 'that issue', 'that repo'), "
                        "use the conversation history below to resolve to actual names. "
                        "Output ONLY the concrete task list with real values filled in."
                    ),
                    HumanMessage(content=f"{user_msg}{retry_note}{history_rule}")
                ]
                split_result = structured_split.invoke(split_prompt)
                if split_result.tasks:
                    atomic_tasks = split_result.tasks
            except Exception as e:
                print(f"(internal) task-split error (falling back to single task): {e}")
            # Only reset stored_results for completely on fresh request (not retry or partial retry)
            if not is_retry and not is_partial_retry:
                stored_results = {}

        # Safeguard: detect unresolved single-letter placeholders in split output
        import re
        placeholder_pattern = re.compile(r'\b(titled|in|to|for)\s+[A-Z]\b')
        has_unresolved = any(placeholder_pattern.search(task) for task in atomic_tasks)
        if has_unresolved:
            print(f"⚠️ Task splitter produced unresolved placeholders: {atomic_tasks} — falling back to single task")
            atomic_tasks = [user_msg]

        # If this is a partial retry from verifier, filter atomic_tasks to only include failed ones
        if is_partial_retry and failed_tasks:
            # Match failed tasks to atomic tasks by checking if the failed task description is contained in atomic task
            filtered_tasks = []
            for atomic_task in atomic_tasks:
                for failed_task in failed_tasks:
                    if failed_task.lower() in atomic_task.lower() or atomic_task.lower() in failed_task.lower():
                        filtered_tasks.append(atomic_task)
                        break
            if filtered_tasks:
                atomic_tasks = filtered_tasks
                print(f"🔄 Partial retry: only re-running {len(atomic_tasks)} failed task(s): {atomic_tasks}")
        
        print(f"📋 Broken into {len(atomic_tasks)} atomic task(s): {atomic_tasks}")

        def select_tools_for_task(task_desc: str):
            """Restrict each atomic task to only the tool(s) it plausibly needs, so a weak model
            can't wander into unrelated tools (e.g. calling create_pull_request during an issue task)
            and then report that irrelevant error as the outcome."""
            t = task_desc.lower()
            selected_names = set()
            if "comment" in t:
                selected_names.add("add_issue_comment")
                selected_names.add("list_issues")
                selected_names.add("get_issue")
            elif "issue" in t:
                selected_names.add("create_issue")
            if "pull request" in t or " pr " in f" {t} " or t.strip().endswith("pr"):
                selected_names.add("create_pull_request")
                selected_names.add("create_or_update_file")
                selected_names.add("get_file_contents")
            elif "branch" in t:
                selected_names.add("create_branch")
            
            # File-related tasks: creating, updating, adding content to files
            file_keywords = ("readme", "file", "change", "add", "create", "write", "update", "modify", "edit", "description", "content", ".md", ".txt", ".py", ".js", ".json", ".yml", ".yaml")
            if any(kw in t for kw in file_keywords):
                selected_names.add("create_or_update_file")
                selected_names.add("get_file_contents")
            
            if "repo" in t and ("create" in t or "make" in t) and "issue" not in t and "pull" not in t:
                selected_names.add("create_repository")
            if "list" in t and "issue" in t:
                selected_names.add("list_issues")

            selected = [tl for tl in tool_all if tl.name in selected_names]
            return selected if selected else tool_all

        async def try_execute(model_name: str, task_prompt: str, tools_for_this_task):
            llm = init_chat_model(model=f"groq:{model_name}", temperature=0.0)
            agent_local = create_agent(llm, tools_for_this_task)
            response_out = await asyncio.wait_for(
                agent_local.ainvoke(
                    {
                        "messages": [
                            {"role": "user", "content": task_prompt}
                        ]
                    },
                    config={"recursion_limit": 50}
                ),
                timeout=TOOL_CALL_TIMEOUT
            )
            text = ""
            tool_calls = []
            tool_results = []
            for message in response_out.get("messages", []):
                if message.type == "ai":
                    if isinstance(message.content, list):
                        text = "\n".join([block.get("text", "") for block in message.content if "text" in block])
                    else:
                        text = message.content
                    # Extract tool calls from the AI message
                    if hasattr(message, 'tool_calls') and message.tool_calls:
                        tool_calls.extend(message.tool_calls)
                elif message.type == "tool":
                    # Capture tool results
                    tool_results.append({
                        "tool": message.name if hasattr(message, 'name') else "unknown",
                        "content": message.content,
                        "tool_call_id": message.tool_call_id if hasattr(message, 'tool_call_id') else None
                    })
            return {"text": text, "tool_calls": tool_calls, "tool_results": tool_results}

        async def run_one_task(task_desc: str) -> dict:
            tools_for_this_task = select_tools_for_task(task_desc)
            scope_note = f"\n \n ###SCOPE: For this specific task, you have exactly ONE job: {task_desc}. You only have access to the tool(s) needed for this — do not attempt anything beyond this single task. Once your tool call succeeds, immediately report success and stop; do not make any further tool calls to 'double check' or do anything extra."
            task_prompt = f"{system_instructions}{sha_rule}\n \n ###CURRENT TASK (this is the only thing to act on and respond to): \n \n {task_desc}{search_context}{retry_note}{history_rule}{scope_note}"
            print("-" * 50)
            print(f"Agent executing: {task_desc} (tools: {[t.name for t in tools_for_this_task]})")
            print("-" * 50)
            for model_attempt in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
                try:
                    result = await try_execute(model_attempt, task_prompt, tools_for_this_task)
                    print(f"(via {model_attempt}): {result['text']}")
                    result['model'] = model_attempt
                    return result
                except asyncio.TimeoutError:
                    print(f"(internal) tool timeout on {model_attempt} after {TOOL_CALL_TIMEOUT}s")
                    continue
                except Exception as e:
                    err_str = str(e)
                    print(f"(internal) tool error on {model_attempt}: {e}")
                    if "rate_limit" in err_str.lower() or "429" in err_str:
                        continue
                    # Handle "repository already exists" as success, not error
                    if "name already exists" in err_str.lower() and "repository" in err_str.lower():
                        return {"text": "The repository already exists — treating this as already done.", "tool_calls": [], "tool_results": [], "model": model_attempt, "error": False}
                    # Handle "branch already exists" as success, not error
                    if "reference already exists" in err_str.lower():
                        return {"text": "The branch already exists — treating this as already done.", "tool_calls": [], "tool_results": [], "model": model_attempt, "error": False}
                    return {"text": f"[INTERNAL_ERROR] {e}", "tool_calls": [], "tool_results": [], "model": model_attempt, "error": True}
            return {"text": "[RATE_LIMITED] All available models are temporarily rate-limited.", "tool_calls": [], "tool_results": [], "model": None, "error": True}

        results = []
        tool_call_results = []
        for task_desc in atomic_tasks:
            prior_result = stored_results.get(task_desc)
            prior_ok = prior_result and not prior_result.get("error", False) and "[INTERNAL_ERROR]" not in prior_result.get("text", "") and "[RATE_LIMITED]" not in prior_result.get("text", "")
            if prior_ok:
                print(f"⏭️ Skipping already-succeeded task: {task_desc}")
                results.append(f"Task: {task_desc}\nResult: {prior_result.get('text', '')}")
                if prior_result.get("tool_results"):
                    tool_call_results.extend(prior_result["tool_results"])
                continue
            task_result = await run_one_task(task_desc)
            stored_results[task_desc] = task_result
            results.append(f"Task: {task_desc}\nResult: {task_result.get('text', '')}")
            if task_result.get("tool_results"):
                tool_call_results.extend(task_result["tool_results"])

        if any("[RATE_LIMITED]" in r for r in results) and all("[RATE_LIMITED]" in r for r in results):
            output_text = "[RATE_LIMITED] All available models are temporarily rate-limited."
        else:
            output_text = "\n\n".join(results)

        print("\n=== Combined Agent Output ===")
        print(output_text)

        return {"final_call": output_text, "atomic_tasks": atomic_tasks, "task_results": stored_results, "tool_call_results": tool_call_results}

    async def VERIFIER(state: agentstate):
        """Node: checks whether the GitHub action actually succeeded — verifies against real GitHub state, not just self-reported text"""
        original_request = state["messages"][-1].content
        agent_output = state.get("final_call", "")
        prior_feedback = state.get("verify_feedback", "")
        tool_call_results = state.get("tool_call_results", [])

        if "[RATE_LIMITED]" in agent_output:
            print("🔎 Verifier: skipped (rate-limited upstream), routing straight to summary.")
            return {
                "final_call": "RATE_LIMITED",
                "verify_feedback": "The AI provider is temporarily rate-limited. No further attempts were made to avoid wasting quota.",
                "retry_count": state.get("retry_count", 0)
            }

        ground_truth = "No live verification was needed — the executor's own report looked clear."
        uncertain_markers = ("error", "fail", "unable", "conflict", "[internal_error]", "validation", "not created", "not able")
        needs_live_check = any(m in agent_output.lower() for m in uncertain_markers)

        if needs_live_check and verify_tools:
            try:
                llm_check = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
                check_agent = create_agent(llm_check, verify_tools)
                tool_results_summary = ""
                if tool_call_results:
                    tool_results_summary = "\n\nTOOL CALLS MADE BY EXECUTOR:\n" + "\n".join([
                        f"- {tr.get('tool', 'unknown')}: {str(tr.get('content', ''))[:200]}" 
                        for tr in tool_call_results
                    ])
                check_prompt = (
                    "You are a fact-checker with read-only GitHub tools (get_issue, "
                    "get_file_contents, list_issues). Do NOT trust the executor's claim below — actually call "
                    "your tools to check what currently exists on GitHub for each part of the user's request. "
                    "Report factually and briefly what you actually found for each part."
                    f"\n\nUSER REQUEST: {original_request}"
                    f"\n\nEXECUTOR'S SELF-REPORTED CLAIM (may be wrong, verify independently): {agent_output}"
                    f"{tool_results_summary}"
                )
                check_result = await check_agent.ainvoke({"messages": [{"role": "user", "content": check_prompt}]})
                for m in check_result.get("messages", []):
                    if m.type == "ai":
                        ground_truth = m.content if isinstance(m.content, str) else str(m.content)
            except Exception as e:
                print(f"(internal) live-check error: {e}")
                ground_truth = f"Live verification itself failed ({e}); falling back to the executor's self-report only."

        llm_verify = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        structured_verify = llm_verify.with_structured_output(VerifyResult)

        prompt_verify = [
            SystemMessage(
                "You are a strict QA reviewer. Trust the LIVE GITHUB CHECK (ground truth from real tool calls) over "
                "the executor's self-report wherever they disagree — the executor's own words can be wrong or overly "
                "pessimistic, the live check is factual. If the live check confirms something exists and matches the "
                "request, treat that part as done even if the executor reported an error for it. For multi-part "
                "requests, state clearly and specifically which parts are confirmed done and which parts genuinely "
                "still need fixing — never report a fully-done request as failed, and never report a partially-done "
                "request as if nothing happened. Only verdict RETRY for a clear, confirmed failure of the core action "
                "(e.g. the repo/issue/file/PR was never created at all). Do NOT retry over minor incidental details "
                "(e.g. slightly different description wording, formatting) — those still count as PASS. Retrying a "
                "step that already succeeded causes real duplicate-creation errors, so only retry when something is "
                "genuinely missing. In your 'reason', describe outcomes only in terms of what was or "
                "wasn't done (e.g. 'the repo was created but the issue was not') — never mention verification "
                "mechanics, tools, checks, or internal process words like 'live check' or 'self-report'."
            ),
            HumanMessage(
                content=f"USER REQUEST: {original_request}\n\nPRIOR ATTEMPT CONTEXT: {prior_feedback}\n\n"
                        f"EXECUTOR SELF-REPORT: {agent_output}\n\nLIVE GITHUB CHECK (ground truth): {ground_truth}"
            )
        ]

        try:
            result = structured_verify.invoke(prompt_verify)
        except Exception as e:
            print(f"(internal) verifier error: {e}")
            return {
                "final_call": "RETRY",
                "verify_feedback": f"Verifier itself failed to run due to an API error ({e}). Treat as inconclusive and retry once, or report to the user if retries are exhausted.",
                "retry_count": state.get("retry_count", 0) + 1,
                "completed_tasks": [],
                "failed_tasks": []
            }
        new_retry_count = state.get("retry_count", 0) + (1 if result.verdict in ("RETRY", "PARTIAL") else 0)

        print(f"🔎 Verifier verdict: {result.verdict} — {result.reason}")
        print(f"   Completed: {result.completed_tasks}")
        print(f"   Remaining: {result.remaining_tasks}")

        return {
            "final_call": result.verdict,
            "verify_feedback": result.reason,
            "retry_count": new_retry_count,
            "completed_tasks": result.completed_tasks,
            "failed_tasks": result.remaining_tasks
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

        if status == "OFF_TOPIC":
            final_text = "That's outside my scope — I only handle GitHub tasks (repos, issues, PRs, files, branches). Try asking about GitHub instead."
            print(f"\n✅ Summary: {final_text}")
            return {"final_call": final_text}

        if status == "META":
            # META responses are already generated, just pass through
            final_text = feedback
            print(f"\n✅ Summary: {final_text}")
            return {"final_call": final_text}

        llm_summary = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        prompt_summary = [
            SystemMessage(
                "Write ONE short, plain-English sentence for the end user reporting what happened. "
                "No stack traces, no error codes, no JSON. If it succeeded, say what was done. "
                "If it did not fully succeed, say plainly what worked and what didn't, no jargon. "
                "This is the FINAL outcome — no further automatic attempts will happen after this. "
                "Do NOT say 'we will retry' or imply any future automatic action; if something didn't work, "
                "say so plainly and suggest the user try sending the request again if they'd like."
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

    def META_HANDLER(state: agentstate):
        """Node: Handles self-awareness/meta questions about the bot's capabilities"""
        original_request = state["messages"][-1].content
        
        meta_responses = {
            "what can you do": "I manage GitHub repos: create repos, issues, PRs, branches, files. Just tell me what you need.",
            "what are your capabilities": "GitHub only: create repos, issues, PRs, branches, read/write files. No search, notifications, or non-GitHub tasks.",
            "who are you": "I'm a GitHub automation agent. I execute repo/issue/PR/file tasks via GitHub MCP. Chat naturally — no prefix needed.",
            "help": "Just ask me to do GitHub things: 'create repo X', 'add issue Y in repo Z', 'make PR for fix', 'add README to repo'.",
            "what do you do": "I automate GitHub tasks. Create repos, issues, PRs, branches, files. Tell me what you need.",
        }
        
        query_lower = original_request.lower().strip()
        for key, response in meta_responses.items():
            if key in query_lower:
                return {"final_call": "META", "verify_feedback": response}
        
        # Fallback for other meta-like questions
        return {"final_call": "META", "verify_feedback": "I'm a GitHub automation agent. I create repos, issues, PRs, branches, and files. What GitHub task can I help with?"}

    def route_llm_1(state: agentstate):
        return state.get("final_call", "END")

    def route_llm_2(state: agentstate):
        return state.get("final_call", "END")

    def route_verifier(state: agentstate):
        if state.get("final_call") in ("PASS", "RATE_LIMITED", "OFF_TOPIC"):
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
    agent_finally.add_node("META_HANDLER", META_HANDLER)

    agent_finally.add_edge(START, "LLM1")
    agent_finally.add_conditional_edges(
        "LLM1",
        route_llm_1,
        {
            "Tavily": "TAVILY",
            "Github": "GITHUB",
            "END": "SUMMARY",
            "OFF_TOPIC": "SUMMARY",
            "META": "META_HANDLER"
        }
    )
    agent_finally.add_edge("TAVILY", "LLM2")
    agent_finally.add_conditional_edges(
        "LLM2",
        route_llm_2,
        {
            "Github": "GITHUB",
            "END": "SUMMARY",
            "OFF_TOPIC": "SUMMARY",
            "META": "META_HANDLER"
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
    agent_finally.add_edge("META_HANDLER", END)

    graph = agent_finally.compile()

    import discord
    from collections import deque

    DISCORD_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "")
    MEMORY_TURNS = 10

    conversation_memory = {}

    def get_history(channel_id):
        if channel_id not in conversation_memory:
            conversation_memory[channel_id] = deque(maxlen=MEMORY_TURNS)
        return conversation_memory[channel_id]

    # Fast-path keywords that indicate direct GitHub intent — skip Tavily search
    GITHUB_KEYWORDS = ("repo", "repository", "issue", "pr", "pull request", "branch", "commit", "file", "github", "README", "readme")

    def is_direct_github_query(text: str) -> bool:
        t = text.lower()
        return any(kw in t for kw in GITHUB_KEYWORDS)

    async def should_include_context(new_query: str, history: deque) -> bool:
        """Check if the new query is related to previous conversation context."""
        if not history:
            return False
        
        recent_context = "\n".join(f"{role}: {text}" for role, text in list(history)[-5:])
        
        llm_check = init_chat_model(model="groq:llama-3.1-8b-instant", temperature=0.0)
        check_prompt = [
            SystemMessage(
                "You are a context relevance classifier. Determine if the NEW USER QUERY is a continuation/follow-up "
                "of the RECENT CONVERSATION, or a completely new unrelated topic. "
                "Return ONLY 'YES' if related (references previous repo, issue, file, task, or is a follow-up question), "
                "or 'NO' if it's a completely new independent request."
            ),
            HumanMessage(
                content=f"RECENT CONVERSATION:\n{recent_context}\n\nNEW USER QUERY: {new_query}\n\nRELATED? (YES/NO):"
            )
        ]
        try:
            result = llm_check.invoke(check_prompt)
            answer = result.content.strip().upper()
            return "YES" in answer
        except Exception as e:
            print(f"(internal) context relevance check error: {e}")
            return False

    intents = discord.Intents.default()
    intents.message_content = True
    discord_client = discord.Client(intents=intents)

    async def run_graph_safe(user_text: str, channel_id) -> str:
        """Runs the graph and returns ONLY the final clean message — never a raw error."""
        history = get_history(channel_id)
        context_note = ""
        
        # Only include context if query is related to previous conversation
        include_context = await should_include_context(user_text, history)
        if include_context and history:
            recent = "\n".join(f"{role}: {text}" for role, text in history)
            context_note = f"\n \n ###RECENT CONVERSATION (last {len(history)} turns, for context only): \n{recent}"

        inputs = {
            "messages": [HumanMessage(content=user_text)],
            "conversation_context": context_note
        }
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
        if not message.content or not message.content.strip():
            return

        # Only respond in DMs or when explicitly mentioned
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_mention = discord_client.user in message.mentions
        if not (is_dm or is_mention):
            return

        user_text = message.content.strip()
        # Remove mention if present
        if is_mention:
            user_text = user_text.replace(f"<@{discord_client.user.id}>", "").strip()

        async with message.channel.typing():
            reply_text = await run_graph_safe(user_text, message.channel.id)
        await message.channel.send(reply_text)

    print("=" * 50)
    print("Relay agent ready. Starting Discord bot...")
    print("In Discord, just chat normally — no prefix needed.")
    print("=" * 50)

    if not DISCORD_TOKEN:
        print("ERROR: DISCORD_BOT_TOKEN is not set in your .env file.")
        return

    await discord_client.start(DISCORD_TOKEN)

if __name__ == "__main__":
    asyncio.run(main())