"""
Chrono-MemBench command line.

Installed as `chrono-cli`; also runs as `python -m algoverse.chrono.cli`.
Run it from the repository root, where `configs/` is.
"""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import yaml

from .training.orchestrator import add_chrono_arguments, run_from_args


def chrono_train_command(args):
    """Train with chrono features."""
    print(f"🚀 Chrono-MemBench training: {args.config} -> {args.output_dir}")
    run_from_args(args)


def standard_train_command(args):
    """Train without chrono features."""
    from .training.lm import standard_train

    print(f"🚀 Standard training: {args.config} -> {args.output_dir}")
    standard_train(args.config, args.output_dir, args.base_path)


def quick_chrono_train(args):
    """Train with configs/chrono_membench.yaml, switched to the chosen model."""
    config_file = Path("configs/chrono_membench.yaml")
    if not config_file.exists():
        raise SystemExit(f"❌ {config_file} not found. Run this from the repository root.")
    config = yaml.safe_load(config_file.read_text())
    config["model"]["type"] = args.model_type
    # Written next to the original so training_base.yaml is still found.
    handle, temp_path = tempfile.mkstemp(prefix="temp_", suffix=".yaml", dir=config_file.parent)
    try:
        with os.fdopen(handle, "w") as f:
            yaml.safe_dump(config, f)
        args.config = temp_path
        chrono_train_command(args)
    finally:
        os.remove(temp_path)


def list_configs(args):
    """List available configurations."""
    configs_dir = Path('configs')
    
    if not configs_dir.exists():
        print("❌ No configs directory found.")
        return
    
    print("📋 Available configurations:")
    print("=" * 50)
    
    # Standard configs
    print("🔧 Standard Training Configs:")
    for config_file in configs_dir.glob('*.yaml'):
        if config_file.stem not in ['training_base', 'chrono_membench']:
            print(f"  • {config_file.stem}")
            print(f"    Path: {config_file}")
    
    # Chrono configs
    print("\n⏱️  Chrono-MemBench Configs:")
    chrono_configs = ['chrono_membench']
    for config_name in chrono_configs:
        config_file = configs_dir / f"{config_name}.yaml"
        if config_file.exists():
            print(f"  • {config_name}")
            print(f"    Path: {config_file}")


def create_config(args):
    """Create a new chrono-membench configuration."""
    config_name = args.name
    config_path = Path(f"configs/{config_name}.yaml")
    
    if config_path.exists() and not args.force:
        print(f"❌ Configuration '{config_name}' already exists. Use --force to overwrite.")
        return
    
    # Load base chrono config
    base_config_path = Path("configs/chrono_membench.yaml")
    if not base_config_path.exists():
        raise SystemExit(f"❌ {base_config_path} not found. Run this from the repository root.")
    
    # Load base config
    with open(base_config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Modify config based on arguments
    if args.model_type:
        config['model']['type'] = args.model_type
    
    if args.temporal_dropout_rate is not None:
        config['chrono']['temporal_dropout']['initial_rate'] = args.temporal_dropout_rate
    
    if args.sae_latent_dim:
        config['chrono']['route_sae']['latent_dim'] = args.sae_latent_dim
    
    if args.max_steps:
        config['training']['max_steps'] = args.max_steps
    
    # Update experiment info
    config['experiment']['name'] = config_name
    config['experiment']['description'] = f"Custom chrono-membench configuration: {config_name}"
    
    # Save config
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✅ Created configuration: {config_path}")


def analyze_results(args):
    """Analyze training results."""
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"❌ Results directory not found: {results_dir}")
        return
    
    print(f"📊 Analyzing results in: {results_dir}")
    print("=" * 50)
    
    # Look for evaluation reports
    eval_reports = list(results_dir.glob("**/evaluation_report.json"))
    
    if not eval_reports:
        print("❌ No evaluation reports found.")
        return
    
    for report_path in eval_reports:
        print(f"\n📄 Report: {report_path}")
        
        try:
            with open(report_path, 'r') as f:
                report = json.load(f)
            
            # Display key metrics
            if 'experiment_info' in report:
                exp_info = report['experiment_info']
                print(f"  🤖 Model: {exp_info.get('model_type', 'unknown')}")
                print(f"  📈 Steps: {exp_info.get('total_steps', 0)}")
                print(f"  📊 Datasets: {exp_info.get('datasets_used', [])}")
            
            if 'chrono_metrics' in report:
                chrono_metrics = report['chrono_metrics']
                final_purity = chrono_metrics.get('final_temporal_purity')
                shown = "not measured" if final_purity is None else f"{final_purity:.4f}"
                print(f"  ⏱️  Final temporal purity: {shown}")
                
                purity_scores = chrono_metrics.get('temporal_purity_scores', [])
                if purity_scores:
                    print(f"  📈 Purity progression: {purity_scores[0]:.4f} → {purity_scores[-1]:.4f}")
        
        except Exception as e:
            print(f"  ❌ Error reading report: {e}")


def evaluate_memory(args):
    """Run the MemBench-X memory benchmarks on a model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .membench_x.evaluators import MemoryEvaluator

    evaluator = MemoryEvaluator(
        AutoModelForCausalLM.from_pretrained(args.model), AutoTokenizer.from_pretrained(args.model)
    )
    for name, result in evaluator.evaluate(num_items=args.num_items).items():
        print(f"{name:<22} accuracy {result['accuracy']:.3f}   chance {result['chance']:.3f}")


def main(argv=None):
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Chrono-MemBench: Enhanced Training with Temporal Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick chrono training
  chrono-cli quick-chrono gemma-2b
  
  # Full chrono training with custom config
  chrono-cli chrono-train --config configs/chrono_membench.yaml
  
  # Standard training (fallback)
  chrono-cli standard-train --config configs/gemma_2b.yaml
  
  # Create custom configuration
  chrono-cli create-config my_experiment --model_type llama-3-8b
  
  # Analyze results
  chrono-cli analyze-results --results_dir outputs/chrono
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Quick chrono training
    quick_parser = subparsers.add_parser(
        'quick-chrono',
        help='Quick chrono-membench training with predefined settings'
    )
    quick_parser.add_argument(
        'model_type',
        choices=['gemma-2b', 'llama-3-8b'],
        help='Model type to train'
    )
    quick_parser.add_argument(
        '--output_dir',
        default='outputs/chrono',
        help='Output directory for trained model'
    )
    add_chrono_arguments(quick_parser)
    quick_parser.set_defaults(func=quick_chrono_train)
    
    # Full chrono training
    chrono_parser = subparsers.add_parser(
        'chrono-train',
        help='Full chrono-membench training with custom configuration'
    )
    chrono_parser.add_argument(
        '--config',
        required=True,
        help='Path to chrono-membench configuration file'
    )
    chrono_parser.add_argument(
        '--output_dir',
        default='outputs/chrono',
        help='Output directory for trained model'
    )
    add_chrono_arguments(chrono_parser)
    chrono_parser.set_defaults(func=chrono_train_command)
    
    # Standard training (fallback)
    standard_parser = subparsers.add_parser(
        'standard-train',
        help='Standard training without chrono-membench features'
    )
    standard_parser.add_argument(
        '--config',
        required=True,
        help='Path to configuration file'
    )
    standard_parser.add_argument(
        '--output_dir',
        default='outputs',
        help='Output directory for trained model'
    )
    standard_parser.add_argument(
        '--base_path',
        default='',
        help='Base path for data files'
    )
    standard_parser.set_defaults(func=standard_train_command)
    
    # Create configuration
    create_parser = subparsers.add_parser(
        'create-config',
        help='Create a new chrono-membench configuration'
    )
    create_parser.add_argument(
        'name',
        help='Name for the new configuration'
    )
    create_parser.add_argument(
        '--model_type',
        choices=['gemma-2b', 'llama-3-8b'],
        help='Model type for the configuration'
    )
    create_parser.add_argument(
        '--temporal_dropout_rate',
        type=float,
        help='Temporal dropout rate'
    )
    create_parser.add_argument(
        '--sae_latent_dim',
        type=int,
        help='SAE latent dimension'
    )
    create_parser.add_argument(
        '--max_steps',
        type=int,
        help='Maximum training steps'
    )
    create_parser.add_argument(
        '--force',
        action='store_true',
        help='Force overwrite existing configuration'
    )
    create_parser.set_defaults(func=create_config)
    
    # List configurations
    list_parser = subparsers.add_parser(
        'list-configs',
        help='List available configurations'
    )
    list_parser.set_defaults(func=list_configs)
    
    # Analyze results
    analyze_parser = subparsers.add_parser(
        'analyze-results',
        help='Analyze training results'
    )
    analyze_parser.add_argument(
        '--results_dir',
        default='outputs/chrono',
        help='Directory containing training results'
    )
    analyze_parser.set_defaults(func=analyze_results)
    
    # Memory benchmarks
    memory_parser = subparsers.add_parser(
        'evaluate-memory',
        help='Run the MemBench-X memory benchmarks on a model'
    )
    memory_parser.add_argument('model', help='Local folder or Hugging Face model name')
    memory_parser.add_argument('--num_items', type=int, default=50, help='Items per benchmark')
    memory_parser.set_defaults(func=evaluate_memory)
    
    # Parse arguments
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    
    if not args.command:
        parser.print_help()
        return
    
    # Execute the chosen command
    args.func(args)


if __name__ == '__main__':
    main()
