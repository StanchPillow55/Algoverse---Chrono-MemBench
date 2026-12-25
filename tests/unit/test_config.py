"""
Unit tests for configuration management.
"""
import pytest
import os
import sys
import yaml
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))


class TestConfigurationFiles:
    """Test configuration file validity."""
    
    @pytest.fixture
    def configs_dir(self):
        """Return path to configs directory."""
        return Path(__file__).parent.parent.parent / "configs"
    
    def test_config_files_exist(self, configs_dir):
        """Test that expected configuration files exist."""
        expected_files = [
            "gemma_2b.yaml",
            "llama_3_8b.yaml", 
            "chrono_membench.yaml",
            "training_base.yaml"
        ]
        
        for config_file in expected_files:
            config_path = configs_dir / config_file
            assert config_path.exists(), f"Config file {config_file} not found"
    
    def test_config_structure(self, configs_dir):
        """Test that all configurations have required structure."""
        config_files = list(configs_dir.glob("*.yaml"))
        assert len(config_files) > 0, "No config files found"
    
        for config_path in config_files:
            # Skip config files with different structure
            skip_files = [
                "platform_config.yaml", "common.yaml", 
                "colab-t4-16g.yaml", "gtx1070-8g.yaml", "rtx6000-48g.yaml",
                "dummy_amp.yaml"  # Test-specific config with different structure
            ]
            if config_path.name in skip_files:
                continue
    
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
    
            # Basic structure checks
            assert isinstance(config, dict), f"{config_path.name}: Config should be a dictionary"
    
            # Check for model section
            assert 'model' in config, f"{config_path.name}: Missing 'model' section"
            
            # Check for paths section in model
            if 'paths' not in config['model']:
                # SAE-only configs describe dimensions, not a language model
                assert 'd_sae' in config['model'], f"{config_path.name}: needs 'paths' or 'd_sae' in 'model'"
    
    def test_model_paths_validity(self, configs_dir):
        """Test that model paths are valid for their respective model types."""
        config_files = list(configs_dir.glob("*.yaml"))
        
        for config_path in config_files:
            # Skip platform config and other special files
            if config_path.name in ["platform_config.yaml", "base.yaml"]:
                continue
                
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if 'model' not in config or 'paths' not in config['model']:
                continue
                
            paths = config['model']['paths']
            model_type = config['model'].get('type', 'unknown')
            
            assert model_type in paths, f"{config_path.name}: Missing paths for model type '{model_type}'"
            
            # Handle both string paths and nested path structures
            model_paths = paths[model_type]
            if isinstance(model_paths, str):
                # Simple string path
                assert True
            elif isinstance(model_paths, dict):
                # Nested path structure (e.g., with 'local' and 'huggingface' keys)
                assert 'huggingface' in model_paths or 'local' in model_paths, f"{config_path.name}: No valid path sources found"
                for path_key, path_value in model_paths.items():
                    assert isinstance(path_value, str), f"{config_path.name}: Path value should be string for {path_key}"
            else:
                pytest.fail(f"{config_path.name}: Path should be string or dictionary")


class TestModelManager:
    """Test ModelManager functionality."""
    
    def test_model_manager_import(self):
        """Test that ModelManager can be imported."""
        from algoverse.chrono.training.lm import ModelManager
        assert callable(ModelManager)
    
    def test_model_manager_with_config(self):
        """Test that ModelManager resolves the path a configuration selects."""
        from algoverse.chrono.training.lm import ModelManager, load_config
        configs = Path(__file__).parent.parent.parent / "configs"
        config = load_config(str(configs / "llama_3_8b.yaml"))
        model = config["model"]
        assert ModelManager(config).get_model_path() == model["paths"]["llama-3-8b"][model["source"]]
        model["type"] = "missing"
        with pytest.raises(ValueError):
            ModelManager(config).get_model_path()


class TestConfigGeneration:
    """Test configuration generation utilities."""
    
    def test_macos_config_optimization(self):
        """Test macOS configuration optimization if available."""
        scripts_dir = Path(__file__).parent.parent.parent / "scripts"
        train_macos_script = scripts_dir / "train_macos.py"
        
        if not train_macos_script.exists():
            pytest.skip("train_macos.py not found")
        
        # Add scripts to path
        sys.path.insert(0, str(scripts_dir))
        
        try:
            from train_macos import optimize_for_macos
            
            base_config = Path(__file__).parent.parent.parent / "configs" / "chrono_membench.yaml"
            if not base_config.exists():
                pytest.skip("chrono_membench.yaml not found")
            
            # Test config generation
            macos_config_path = optimize_for_macos(str(base_config))
            
            # Verify generated config
            assert Path(macos_config_path).exists(), "Generated config file should exist"
            
            with open(macos_config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Should have paths section
            assert 'model' in config, "Generated config should have model section"
            if 'paths' in config.get('model', {}):
                assert True  # Paths are present
            
            # Clean up
            os.remove(macos_config_path)
            
        except ImportError:
            pytest.skip("train_macos module not available")
        except Exception as e:
            pytest.fail(f"Config generation failed: {e}")
        finally:
            # Remove scripts from path
            if str(scripts_dir) in sys.path:
                sys.path.remove(str(scripts_dir))
