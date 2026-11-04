"""Test configuration and imports before running the full two-rounds test."""

import sys
from pathlib import Path

def test_imports():
    """Test all required imports."""
    print("Testing imports...")
    try:
        from dotenv import dotenv_values
        print("✓ dotenv")

        from openai import AsyncOpenAI
        print("✓ openai")

        from aiopslab.multi_agent.diagnosis import ExpertAgent, diagnose_team
        print("✓ diagnosis")

        from aiopslab.multi_agent.experts import load_expert_pool
        print("✓ experts")

        from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
        print("✓ evidence_workspace")

        from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation
        print("✓ shared_memory")

        from aiopslab.multi_agent.service_metadata import collect_service_metadata
        print("✓ service_metadata")

        from aiopslab.orchestrator import Orchestrator
        print("✓ orchestrator")

        from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR
        print("✓ paths")

        print("\n✓ All imports successful!\n")
        return True
    except Exception as e:
        print(f"\n✗ Import failed: {e}\n")
        return False


def test_config():
    """Test configuration files."""
    print("Testing configuration...")
    try:
        from dotenv import dotenv_values
        from aiopslab.paths import BASE_PARENT_DIR

        env_file = BASE_PARENT_DIR / '.env'
        if not env_file.exists():
            print(f"✗ .env file not found: {env_file}")
            return False

        settings = dotenv_values(env_file)

        # Check Qwen config
        qwen_key = settings.get('QWEN_API_KEY')
        qwen_url = settings.get('QWEN_BASE_URL')
        qwen_model = settings.get('QWEN_MODEL')

        if not qwen_key:
            print("✗ QWEN_API_KEY not found in .env")
            return False
        print(f"✓ QWEN_API_KEY: {qwen_key[:20]}... (length: {len(qwen_key)})")

        if not qwen_url:
            print("✗ QWEN_BASE_URL not found in .env")
            return False
        print(f"✓ QWEN_BASE_URL: {qwen_url}")

        if not qwen_model:
            print("✗ QWEN_MODEL not found in .env")
            return False
        print(f"✓ QWEN_MODEL: {qwen_model}")

        # Check DeepSeek config (optional)
        deepseek_key = settings.get('DEEPSEEK_API_KEY')
        if deepseek_key:
            print(f"✓ DEEPSEEK_API_KEY: {deepseek_key[:20]}...")

        print("\n✓ Configuration valid!\n")
        return True
    except Exception as e:
        print(f"\n✗ Configuration test failed: {e}\n")
        return False


def test_expert_pool():
    """Test expert pool loading."""
    print("Testing expert pool...")
    try:
        from aiopslab.multi_agent.experts import load_expert_pool

        pool = load_expert_pool()
        print(f"✓ Expert pool loaded: {len(pool.roles)} roles")

        for role in pool.roles:
            print(f"  - {role.id}: {role.description[:50]}...")

        print("\n✓ Expert pool test passed!\n")
        return True
    except Exception as e:
        print(f"\n✗ Expert pool test failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_shared_memory():
    """Test SharedMemory initialization."""
    print("Testing SharedMemory...")
    try:
        from aiopslab.multi_agent.shared_memory import SharedMemory
        from aiopslab.paths import RESULTS_DIR

        memory_path = RESULTS_DIR / 'test_shared_memory'
        memory = SharedMemory(memory_path)

        print(f"✓ SharedMemory initialized at: {memory_path}")

        # Test query
        experiences = memory.query(
            context={'application': 'test', 'namespace': 'test-ns'},
            services={},
            before='2099-12-31T23:59:59Z'
        )
        print(f"✓ Query returned {len(experiences)} experiences")

        print("\n✓ SharedMemory test passed!\n")
        return True
    except Exception as e:
        print(f"\n✗ SharedMemory test failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_results_dir():
    """Test results directory."""
    print("Testing results directory...")
    try:
        from aiopslab.paths import RESULTS_DIR

        if not RESULTS_DIR.exists():
            print(f"Creating results directory: {RESULTS_DIR}")
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        print(f"✓ Results directory: {RESULTS_DIR}")

        # Test write permission
        test_file = RESULTS_DIR / 'test_write.txt'
        test_file.write_text('test')
        test_file.unlink()
        print("✓ Write permission confirmed")

        print("\n✓ Results directory test passed!\n")
        return True
    except Exception as e:
        print(f"\n✗ Results directory test failed: {e}\n")
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("PRE-FLIGHT CHECKS FOR TWO-ROUNDS TEST")
    print("="*80)
    print()

    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Expert Pool", test_expert_pool),
        ("SharedMemory", test_shared_memory),
        ("Results Directory", test_results_dir),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"✗ {name} test crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    print("="*80)
    print("SUMMARY")
    print("="*80)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    all_passed = all(result for _, result in results)

    print()
    if all_passed:
        print("✓ ALL TESTS PASSED! Ready to run two-rounds test.")
        print()
        print("Run the test with:")
        print("  python3 run_two_rounds.py --provider qwen")
        return 0
    else:
        print("✗ SOME TESTS FAILED! Please fix the issues before running.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
