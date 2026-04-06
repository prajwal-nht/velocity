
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
        # Rep-level stats
        total_gt_reps = sum(r['ground_truth_reps'] for r in successful_tests)
        total_pred_reps = sum(r['predicted_reps'] for r in successful_tests)
        perfect_matches = sum(1 for r in successful_tests if r['rep_difference'] == 0)
        avg_accuracy = sum(r['accuracy'] for r in successful_tests) / len(successful_tests)
        
        # Frame-level stats aggregation
        total_frames = 0
        correct_frames = 0
        overall_class_total = {}
        overall_class_correct = {}
        all_mismatches = []
        
        for r in successful_tests:
            fm = r.get('frame_level_accuracy', {})
            if fm:
                total_frames += fm.get('total_frames', 0)
                correct_frames += fm.get('correct_frames', 0)
                
                # Aggregate per-class
                class_metrics = fm.get('per_class_metrics', {})
                for label, stats in class_metrics.items():
                    overall_class_total[label] = overall_class_total.get(label, 0) + stats['total']
                    overall_class_correct[label] = overall_class_correct.get(label, 0) + stats['correct']
                
                # Aggregate mismatches for confusion
                all_mismatches.extend(fm.get('mismatches', []))

        if total_gt_reps > 0:
            overall_rep_accuracy = max(0, (1 - abs(total_gt_reps - total_pred_reps) / total_gt_reps) * 100)
        else:
            overall_rep_accuracy = 0.0
        
        print(f"Total Videos Processed:  {len(successful_tests)}/{total_videos}")
        print(f"Failed Tests:            {len(failed_tests)}")
        print(f"REP-LEVEL ACCURACY:")
        print(f"  Perfect Matches:       {perfect_matches} ({perfect_matches/len(successful_tests)*100:.1f}%)")
        print(f"  Average Accuracy:      {avg_accuracy:.2f}%")
        print(f"  Overall Accuracy:      {overall_rep_accuracy:.2f}%")
        print(f"  Total Ground Truth:    {total_gt_reps} reps")
        print(f"  Total Predicted:       {total_pred_reps} reps")

        if total_frames > 0:
            overall_frame_acc = (correct_frames / total_frames * 100)
            print(f"\nFRAME-LEVEL ACCURACY:")
            print(f"  Overall Accuracy:      {correct_frames}/{total_frames} = {overall_frame_acc:.2f}%")
            
            print(f"\nPER-CLASS FRAME ACCURACY:")
            print(f"{'Label':<20} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
            print("-" * 50)
            for label in sorted(overall_class_total.keys()):
                t = overall_class_total[label]
                c = overall_class_correct.get(label, 0)
                acc = (c / t * 100) if t > 0 else 0
                print(f"{label:<20} {c:>8} {t:>8} {acc:>9.1f}%")
            
            # Confusion analysis
            confusion = {}
            for m in all_mismatches:
                key = (m['gt'], m['pred'])
                confusion[key] = confusion.get(key, 0) + 1
            
            print("\nTOP CONFUSIONS (GT → Predicted):")
            print(f"{'GT Label':<20} {'Predicted As':<20} {'Count':>6}")
            print("-" * 50)
            for (gt_lbl, pred_lbl), count in sorted(confusion.items(), key=lambda x: -x[1])[:10]:
                print(f"{gt_lbl:<20} {pred_lbl:<20} {count:>6}")
        
        print(f"\n{'='*80}")
        print(f"DETAILED VIDEO BREAKDOWN")
        print(f"{'='*80}")
        print(f"{'Video':<40} {'GT Rep':>6} {'Pred':>4} {'Diff':>5} {'Frame Acc':>10}")
        print(f"{'-'*80}")
        
        for r in successful_tests:
            video_name = Path(r['video_path']).name[:38]
            frame_acc = r.get('frame_level_accuracy', {}).get('overall_accuracy', 0)
            print(f"{video_name:<40} {r['ground_truth_reps']:>6} {r['predicted_reps']:>4} "
                  f"{r['rep_difference']:>+5} {frame_acc:>9.1f}%")
        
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
        'average_rep_accuracy': avg_accuracy if successful_tests else 0,
        'overall_rep_accuracy': overall_rep_accuracy if successful_tests else 0,
        'total_frames': total_frames if successful_tests else 0,
        'correct_frames': correct_frames if successful_tests else 0,
        'overall_frame_accuracy': (correct_frames / total_frames * 100) if successful_tests and total_frames > 0 else 0,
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
    run_batch_validation(str(folder_path), exercise_name="deadlift1", save_videos=False, cycle_name="up_down")
