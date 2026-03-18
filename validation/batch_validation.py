
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from validation.validation_runner import ValidationRunner


def discover_test_pairs(folder_path: str) -> List[Tuple[str, str]]:

    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
    videos = []
    for ext in video_extensions:
        videos.extend(folder.glob(f'*{ext}'))
    
    pairs = []
    for video in videos:
        csv_file = video.with_suffix('.csv')
        if csv_file.exists():
            pairs.append((str(video), str(csv_file)))
        else:
            print(f"Warning: No CSV found for {video.name}")
    
    return pairs


def run_batch_validation(folder_path: str, exercise_name: str = "deadlift", save_videos: bool = False, cycle_name: str = "default"):

    print(f"\n{'='*80}")
    print(f"BATCH VALIDATION")
    print(f"{'='*80}")
    print(f"Folder: {folder_path}")
    print(f"Exercise: {exercise_name}")
    print(f"{'='*80}\n")
    
    pairs = discover_test_pairs(folder_path)
    total_videos = len(pairs)
    
    if total_videos == 0:
        print("No video+CSV pairs found!")
        return
    
    print(f"Found {total_videos} video+CSV pairs\n")
    
    runner = ValidationRunner(debug=False, save_videos=save_videos, cycle_name=cycle_name)
    
    all_results = []
    for i, (video_path, csv_path) in enumerate(pairs, 1):
        video_name = Path(video_path).name
        print(f"\n[{i}/{total_videos}] Processing: {video_name}")
        print(f"{'-'*80}")
        
        try:
            results = runner.validate_video(video_path, csv_path, exercise_name)
            all_results.append(results)
            
            print(f"Ground Truth: {results['ground_truth_reps']} reps")
            print(f"Predicted:    {results['predicted_reps']} reps")
            print(f"Difference:   {results['rep_difference']:+d}")
            print(f"Accuracy:     {results['accuracy']}%")
            
        except Exception as e:
            print(f"ERROR: {str(e)}")
        
            all_results.append({
                'video_path': video_path,
                'csv_path': csv_path,
                'exercise': exercise_name,
                'error': str(e),
                'ground_truth_reps': 0,
                'predicted_reps': 0,
                'rep_difference': 0,
                'accuracy': 0.0
            })
    
    print(f"\n{'='*80}")
    print(f"AGGREGATED RESULTS")
    print(f"{'='*80}\n")
    
    successful_tests = [r for r in all_results if 'error' not in r]
    failed_tests = [r for r in all_results if 'error' in r]
    
    if successful_tests:
        total_gt_reps = sum(r['ground_truth_reps'] for r in successful_tests)
        total_pred_reps = sum(r['predicted_reps'] for r in successful_tests)
        perfect_matches = sum(1 for r in successful_tests if r['rep_difference'] == 0)
        avg_accuracy = sum(r['accuracy'] for r in successful_tests) / len(successful_tests)
        
        if total_gt_reps > 0:
            overall_accuracy = max(0, (1 - abs(total_gt_reps - total_pred_reps) / total_gt_reps) * 100)
        else:
            overall_accuracy = 0.0
        
        print(f"Total Videos Processed:  {len(successful_tests)}/{total_videos}")
        print(f"Failed Tests:            {len(failed_tests)}")
        print(f"Perfect Matches:         {perfect_matches} ({perfect_matches/len(successful_tests)*100:.1f}%)")
        print(f"Average Accuracy:        {avg_accuracy:.2f}%")
        print(f"Overall Accuracy:        {overall_accuracy:.2f}%")
        print(f"Total Ground Truth Reps: {total_gt_reps}")
        print(f"Total Predicted Reps:    {total_pred_reps}")
        print(f"Total Difference:        {total_pred_reps - total_gt_reps:+d}")
        
        print(f"\n{'='*80}")
        print(f"DETAILED BREAKDOWN")
        print(f"{'='*80}")
        print(f"{'Video':<40} {'GT':>4} {'Pred':>4} {'Diff':>5} {'Acc':>6}")
        print(f"{'-'*80}")
        
        for r in successful_tests:
            video_name = Path(r['video_path']).name[:38]
            print(f"{video_name:<40} {r['ground_truth_reps']:>4} {r['predicted_reps']:>4} "
                  f"{r['rep_difference']:>+5} {r['accuracy']:>5.1f}%")
        
        if failed_tests:
            print(f"\n{'='*80}")
            print(f"FAILED TESTS")
            print(f"{'='*80}")
            for r in failed_tests:
                video_name = Path(r['video_path']).name
                print(f"{video_name}: {r['error']}")
    
    else:
        print("All tests failed!")
    
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = output_dir / f"batch_summary_{timestamp}.json"
    
    summary = {
        'timestamp': timestamp,
        'folder': folder_path,
        'exercise': exercise_name,
        'total_videos': total_videos,
        'successful_tests': len(successful_tests),
        'failed_tests': len(failed_tests),
        'perfect_matches': perfect_matches if successful_tests else 0,
        'average_accuracy': avg_accuracy if successful_tests else 0,
        'overall_accuracy': overall_accuracy if successful_tests else 0,
        'total_ground_truth_reps': total_gt_reps if successful_tests else 0,
        'total_predicted_reps': total_pred_reps if successful_tests else 0,
        'results': all_results
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"Summary saved to: {summary_file}")
    print(f"{'='*80}\n")
    
    return summary


if __name__ == "__main__":
    # Get the script's directory and construct path relative to it
    script_dir = Path(__file__).parent
    folder_path = script_dir / "testingdata_validation"
    # Cycle name: "down_first" for Going Down → Rest Down → Going Up → Rest Up
    run_batch_validation(str(folder_path), exercise_name="deadlift", save_videos=True, cycle_name="down_first")
