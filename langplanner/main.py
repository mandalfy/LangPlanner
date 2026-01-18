"""
LangPlanner: Main Pipeline and CLI

Orchestrates the full NL-to-PDDL-to-Plan pipeline with semantic verification.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
import typer

from langplanner.translator import LLMTranslator, WorldState, create_default_world_state
from langplanner.planner import SymbolicPlanner, PlanResult, PlanStep
from langplanner.checker import SemanticChecker, CheckResult

app = typer.Typer(
    name="langplanner",
    help="LLM-Based Neuro-Symbolic Planner for Blocks World"
)
console = Console()


@dataclass
class PipelineResult:
    """Complete pipeline execution result."""
    success: bool
    command: str
    pddl_problem: Optional[str] = None
    plan: Optional[list[PlanStep]] = None
    check_result: Optional[CheckResult] = None
    error: Optional[str] = None
    retries: int = 0


class LangPlannerPipeline:
    """
    Complete pipeline: NL Command → PDDL → Plan → Verify
    
    Supports autoregressive re-prompting on verification failure.
    """
    
    def __init__(self, max_retries: int = 3):
        self.translator = LLMTranslator()
        self.planner = SymbolicPlanner()
        self.checker = SemanticChecker()
        self.max_retries = max_retries
    
    def run(
        self,
        command: str,
        world_state: Optional[WorldState] = None,
        verbose: bool = False
    ) -> PipelineResult:
        """
        Execute the full planning pipeline.
        
        Args:
            command: Natural language command
            world_state: Current world state (optional)
            verbose: Print intermediate results
            
        Returns:
            PipelineResult with plan or error
        """
        if world_state is None:
            world_state = create_default_world_state()
        
        retries = 0
        current_command = command
        
        while retries <= self.max_retries:
            # Step 1: Translate NL to PDDL
            if verbose:
                console.print(f"\n[bold blue]Step 1:[/] Translating command...")
            
            translation = self.translator.translate(current_command, world_state)
            
            if not translation.success:
                return PipelineResult(
                    success=False,
                    command=command,
                    error=f"Translation failed: {translation.error}",
                    retries=retries
                )
            
            if verbose:
                console.print("[green]✓[/] PDDL generated")
                console.print(Syntax(
                    translation.pddl_problem, 
                    "lisp", 
                    theme="monokai"
                ))
            
            # Step 2: Run symbolic planner
            if verbose:
                console.print(f"\n[bold blue]Step 2:[/] Running Fast Downward planner...")
            
            plan_result = self.planner.plan(translation.pddl_problem)
            
            if not plan_result.success:
                # Check if it's a goal issue
                if "unsolvable" in str(plan_result.error).lower():
                    return PipelineResult(
                        success=False,
                        command=command,
                        pddl_problem=translation.pddl_problem,
                        error=f"No plan exists: The goal may be impossible from current state",
                        retries=retries
                    )
                return PipelineResult(
                    success=False,
                    command=command,
                    pddl_problem=translation.pddl_problem,
                    error=f"Planning failed: {plan_result.error}",
                    retries=retries
                )
            
            if verbose:
                console.print(f"[green]✓[/] Plan found ({len(plan_result.plan)} steps)")
                for i, step in enumerate(plan_result.plan, 1):
                    console.print(f"   {i}. {step}")
            
            # Step 3: Verify plan semantically
            if verbose:
                console.print(f"\n[bold blue]Step 3:[/] Verifying plan semantics...")
            
            # First do rule-based check
            logical_valid, logical_errors = self.checker.check_logical_consistency(
                plan_result.plan,
                world_state.blocks
            )
            
            if not logical_valid:
                if verbose:
                    console.print(f"[red]✗[/] Logical errors found: {logical_errors}")
                
                # Retry with corrected info
                retries += 1
                current_command = f"{command} (Previous attempt had errors: {logical_errors})"
                continue
            
            # Then do LLM semantic check
            check_result = self.checker.check(
                original_command=command,
                plan=plan_result.plan,
                pddl_goal=translation.goal_description
            )
            
            if verbose:
                console.print(f"Valid: {check_result.is_valid}, "
                             f"Confidence: {check_result.confidence:.0%}")
            
            if check_result.is_valid or check_result.confidence >= 0.7:
                if verbose:
                    console.print("[green]✓[/] Plan verified!")
                
                return PipelineResult(
                    success=True,
                    command=command,
                    pddl_problem=translation.pddl_problem,
                    plan=plan_result.plan,
                    check_result=check_result,
                    retries=retries
                )
            
            # Verification failed - retry with corrections
            if check_result.corrected_goal:
                if verbose:
                    console.print(f"[yellow]⚠[/] Retrying with corrected goal...")
                current_command = f"{command} (Correction: {check_result.corrected_goal})"
            elif check_result.issues:
                current_command = f"{command} (Fix these issues: {check_result.issues})"
            
            retries += 1
        
        return PipelineResult(
            success=False,
            command=command,
            pddl_problem=translation.pddl_problem if translation else None,
            plan=plan_result.plan if plan_result else None,
            error=f"Failed after {retries} retries",
            retries=retries
        )


def format_plan_output(result: PipelineResult) -> None:
    """Format and print pipeline result."""
    if result.success:
        console.print(Panel.fit(
            f"[bold green]✓ Planning Successful[/]\n\n"
            f"[bold]Command:[/] {result.command}\n"
            f"[bold]Retries:[/] {result.retries}",
            title="LangPlanner Result"
        ))
        
        # Plan table
        table = Table(title="Generated Plan")
        table.add_column("Step", justify="right", style="cyan")
        table.add_column("Action", style="green")
        table.add_column("Parameters", style="yellow")
        
        for i, step in enumerate(result.plan, 1):
            table.add_row(str(i), step.action, ", ".join(step.parameters))
        
        console.print(table)
        
        # Verification info
        if result.check_result:
            console.print(f"\n[dim]Verification confidence: "
                         f"{result.check_result.confidence:.0%}[/]")
    else:
        console.print(Panel.fit(
            f"[bold red]✗ Planning Failed[/]\n\n"
            f"[bold]Command:[/] {result.command}\n"
            f"[bold]Error:[/] {result.error}",
            title="LangPlanner Error"
        ))


@app.command()
def plan(
    command: str = typer.Argument(..., help="Natural language command"),
    blocks: str = typer.Option(
        "red,blue,green",
        "--blocks", "-b",
        help="Comma-separated list of block names/colors"
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose", "-v",
        help="Show intermediate steps"
    ),
    retries: int = typer.Option(
        3,
        "--retries", "-r",
        help="Maximum retry attempts"
    )
):
    """
    Translate a natural language command to a plan.
    
    Example:
        langplanner plan "Put the red block on the blue block"
    """
    # Parse blocks
    block_list = [b.strip().lower() for b in blocks.split(",")]
    world_state = create_default_world_state(block_list)
    
    console.print(f"\n[bold]🤖 LangPlanner[/]")
    console.print(f"Command: [cyan]{command}[/]")
    console.print(f"Blocks: {', '.join(block_list)}\n")
    
    try:
        pipeline = LangPlannerPipeline(max_retries=retries)
        result = pipeline.run(command, world_state, verbose=verbose)
        format_plan_output(result)
        
        if not result.success:
            raise typer.Exit(1)
            
    except ImportError as e:
        console.print(f"[red]Error:[/] {e}")
        console.print("\nInstall dependencies: pip install -r requirements.txt")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error:[/] {e}")
        raise typer.Exit(1)


@app.command()
def validate(
    problem_file: Path = typer.Argument(..., help="Path to PDDL problem file")
):
    """Validate a PDDL problem file."""
    if not problem_file.exists():
        console.print(f"[red]Error:[/] File not found: {problem_file}")
        raise typer.Exit(1)
    
    try:
        planner = SymbolicPlanner()
        with open(problem_file) as f:
            pddl = f.read()
        
        is_valid, error = planner.validate_pddl(pddl)
        
        if is_valid:
            console.print(f"[green]✓[/] PDDL is valid")
        else:
            console.print(f"[red]✗[/] Invalid PDDL: {error}")
            raise typer.Exit(1)
            
    except ImportError as e:
        console.print(f"[red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command()
def demo():
    """Run a demonstration of the planning pipeline."""
    console.print("\n[bold]🎮 LangPlanner Demo[/]\n")
    
    examples = [
        "Put the red block on the blue block",
        "Stack green on top of red which is on blue",
        "Clear the table by stacking all blocks"
    ]
    
    console.print("Available demo commands:")
    for i, ex in enumerate(examples, 1):
        console.print(f"  {i}. {ex}")
    
    console.print("\nRunning first example...\n")
    
    try:
        pipeline = LangPlannerPipeline()
        world_state = create_default_world_state(["red", "blue", "green"])
        result = pipeline.run(examples[0], world_state, verbose=True)
        format_plan_output(result)
    except Exception as e:
        console.print(f"[red]Error:[/] {e}")
        raise typer.Exit(1)


def main():
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    main()
