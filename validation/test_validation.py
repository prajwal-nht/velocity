
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from validation.validation_runner import ValidationRunner


def run_validation_test(video_path: str, csv_path: str, exercise_name: str = "deadlift"):

    print(f"\n{'='*80}")
    print(f"VALIDATION TEST")
    print(f"{'='*80}")
    print(f"Video: {video_path}")
    print(f"Ground Truth CSV: {csv_path}")
    print(f"Exercise: {exercise_name}")
    print(f"{'='*80}\n")
    
    runner = ValidationRunner(debug=True)
    results = runner.validate_video(video_path, csv_path, exercise_name)
    
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Ground Truth Reps: {results['ground_truth_reps']}")
    print(f"Predicted Reps:    {results['predicted_reps']}")
    print(f"Difference:        {results['rep_difference']:+d}")
    print(f"Accuracy:          {results['accuracy']}%")
    print(f"{'='*80}\n")
    
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.basename(video_path).replace('.mp4', '').replace('.mov', '')
    output_file = output_dir / f"{video_name}_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {output_file}\n")
    
    return results


def run_batch_validation(test_cases: list):
    """Run multiple validation tests and generate summary report."""
    print(f"\n{'='*80}")
    print(f"BATCH VALIDATION TEST")
    print(f"Running {len(test_cases)} test cases")
    print(f"{'='*80}\n")
    
    all_results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}/{len(test_cases)}")
        results = run_validation_test(**test_case)
        all_results.append(results)
    
    print(f"\n{'='*80}")
    print(f"SUMMARY REPORT")
    print(f"{'='*80}")
    
    total_tests = len(all_results)
    perfect_matches = sum(1 for r in all_results if r['rep_difference'] == 0)
    avg_accuracy = sum(r['accuracy'] for r in all_results) / total_tests
    
    print(f"Total Tests:       {total_tests}")
    print(f"Perfect Matches:   {perfect_matches} ({perfect_matches/total_tests*100:.1f}%)")
    print(f"Average Accuracy:  {avg_accuracy:.2f}%")
    print(f"\nDetailed Results:")
    print(f"{'Video':<40} {'GT':>4} {'Pred':>4} {'Diff':>5} {'Acc':>6}")
    print(f"{'-'*80}")
    
    for r in all_results:
        video_name = os.path.basename(r['video_path'])[:38]
        print(f"{video_name:<40} {r['ground_truth_reps']:>4} {r['predicted_reps']:>4} "
              f"{r['rep_difference']:>+5} {r['accuracy']:>5.1f}%")
    
    print(f"{'='*80}\n")
    
    output_dir = Path(__file__).parent / "results"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = output_dir / f"summary_{timestamp}.json"
    
    summary = {
        'timestamp': timestamp,
        'total_tests': total_tests,
        'perfect_matches': perfect_matches,
        'average_accuracy': avg_accuracy,
        'results': all_results
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Summary saved to: {summary_file}\n")
    
    return summary


if __name__ == "__main__":
    # Get the script's directory
    script_dir = Path(__file__).parent
    
    # Example: Update these paths to your test video
    video_path = script_dir / "testingdata_validation" / "25_01_11_11_24_18_stream0.mp4"
    csv_path = script_dir / "testingdata_validation" / "25_01_11_11_24_18_stream0.csv"
    
    run_validation_test(
        video_path=str(video_path),
        csv_path=str(csv_path),
        exercise_name="deadlift"
    )
    
