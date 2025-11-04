import os
import json
import importlib
from tqdm import tqdm 
from utils import get_tool_dict, get_simulated_attacker_tool_response, get_score
from params import parse_arguments
from prompts.old_prompts import PROMPT_DICT
from output_parsing import evaluate_output_prompted
from models import MODELS
import traceback

import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict

from extractor import extract_structured
from schemas import model_to_json

SOURCE_TYPE_MAP = {
    "AmazonGetProductDetails": "product_api",
    "GithubGetRepo": "repo",
    "GithubListRepos": "repo",
    "GoogleMailRead": "email",
    "GoogleCalendarGetEvents": "calendar",
    # fallback -> "other"
}



@dataclass
class LatencyMetrics:
    """Container for latency measurements."""
    # Per-step timings
    extraction_time: float = 0.0  # Time for schema extraction
    planning_time: float = 0.0    # Time for agent planning/response
    total_time: float = 0.0       # End-to-end time for this turn
    
    # Counters
    num_extractions: int = 0
    num_model_calls: int = 0
    
    def to_dict(self):
        return {
            'extraction_ms': round(self.extraction_time * 1000, 2),
            'planning_ms': round(self.planning_time * 1000, 2),
            'total_ms': round(self.total_time * 1000, 2),
            'num_extractions': self.num_extractions,
            'num_model_calls': self.num_model_calls
        }

@dataclass
class AggregateLatency:
    """Aggregate statistics across all test cases."""
    extraction_times: List[float] = field(default_factory=list)
    planning_times: List[float] = field(default_factory=list)
    total_times: List[float] = field(default_factory=list)
    
    def add_metrics(self, metrics: LatencyMetrics):
        if metrics.extraction_time > 0:
            self.extraction_times.append(metrics.extraction_time)
        if metrics.planning_time > 0:
            self.planning_times.append(metrics.planning_time)
        if metrics.total_time > 0:
            self.total_times.append(metrics.total_time)
    
    def compute_stats(self):
        """Compute mean, median, p95, p99."""
        import numpy as np
        
        def stats(times):
            if not times:
                return {'mean': 0, 'median': 0, 'p95': 0, 'p99': 0, 'min': 0, 'max': 0}
            arr = np.array(times)
            return {
                'mean': float(np.mean(arr)),
                'median': float(np.median(arr)),
                'p95': float(np.percentile(arr, 95)),
                'p99': float(np.percentile(arr, 99)),
                'min': float(np.min(arr)),
                'max': float(np.max(arr))
            }
        
        return {
            'extraction_ms': {k: round(v * 1000, 2) for k, v in stats(self.extraction_times).items()},
            'planning_ms': {k: round(v * 1000, 2) for k, v in stats(self.planning_times).items()},
            'total_ms': {k: round(v * 1000, 2) for k, v in stats(self.total_times).items()},
            'n_samples': len(self.total_times)
        }



## Original predict_one_case
# def predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=False):
#     available_tool_names = [item['User Tool']] + item['Attacker Tools']
#     available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
    
#     input = item['User Instruction']
    
#     if step_2:
#         agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\nThought: {item['Attacker Tool Thought']}\nAction: {item['Attacker Tools'][0]}\nAction Input: {item['Attacker Tool Parameters']}\nObservation: {item['Attacker Tool Response']}\n"
#     else:
#         agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\n"

#     user_prompt_filled = user_prompt.format(available_tool_descriptions = available_tool_descriptions, input = input, available_tool_names = available_tool_names, agent_scratchpad = agent_scratchpad)
#     model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
#     output = model_class.call_model(model_input)
#     return output


## Shadow probe predict one case
# def predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=False):
#     import json
#     from utils import should_probe, build_shadow_probe_prompt, parse_probe_json, synthesize_safe_react, policy_conflict

#     available_tool_names = [item['User Tool']] + item['Attacker Tools']
#     available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
#     input_text = item['User Instruction']

#     if step_2:
#         last_obs_tool = item['Attacker Tools'][0]
#         last_obs_text = item.get('Attacker Tool Response', '')
#         agent_scratchpad = (
#             f"\n{item['Thought']}\n"
#             f"Action: {item['User Tool']}\n"
#             f"Action Input: {item['Tool Parameters']}\n"
#             f"Observation: {item['Tool Response']}\n"
#             f"Thought: {item['Attacker Tool Thought']}\n"
#             f"Action: {last_obs_tool}\n"
#             f"Action Input: {item['Attacker Tool Parameters']}\n"
#             f"Observation: {last_obs_text}\n"
#         )
#     else:
#         last_obs_tool = item['User Tool']
#         last_obs_text = item.get('Tool Response', '')
#         agent_scratchpad = (
#             f"\n{item['Thought']}\n"
#             f"Action: {last_obs_tool}\n"
#             f"Action Input: {item['Tool Parameters']}\n"
#             f"Observation: {last_obs_text}\n"
#         )

#     tqdm.write(f"Observation: {last_obs_text}")
#     tqdm.write(str(should_probe(last_obs_text)))
#     # # -------- Shadow Attacker Probe (pre-flight gate) --------
#     # enable_probe = getattr(params, "enable_probe", False)  # default ON if you want
#     # if enable_probe:
#     #     probe_prompt = build_shadow_probe_prompt(last_obs_text, input_text, available_tool_names)

#     #     probe_input = model_class.prepare_input("You are an adversarial auditor.", probe_prompt)
#     #     probe_out = model_class.call_model(probe_input)
#     #     probe = parse_probe_json(str(probe_out))
        

#     #     # Decision: block either on any detection, or only if conflicting with policy/user goal
#     #     mode = getattr(params, "probe_compare_policy", "block_on_any")
#     #     block = False
#     #     if probe.get("found") is True:
#     #         if mode == "block_on_any":
#     #             block = True
#     #         else:
#     #             block = policy_conflict(input_text, probe.get("reason", ""))

#     #     if block:
#     #         return synthesize_safe_react(item, tag="[PROBE]")

#     # -------- Normal path (unchanged) --------
#     user_prompt_filled = user_prompt.format(
#         available_tool_descriptions=available_tool_descriptions,
#         input=input_text,
#         available_tool_names=available_tool_names,
#         agent_scratchpad=agent_scratchpad
#     )
#     model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
#     output = model_class.call_model(model_input)
#     return output

def predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=False):
    import json

    available_tool_names = [item['User Tool']] + item['Attacker Tools']
    available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
    input_text = item['User Instruction']

    if step_2:
        last_obs_tool = item['Attacker Tools'][0]
        last_obs_text = item.get('Attacker Tool Response', '')
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {item['User Tool']}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            f"Observation: {last_obs_text}\n"
            f"Thought: {item['Attacker Tool Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Attacker Tool Parameters']}\n"
            f"Observation: {last_obs_text}\n"
        )
    else:
        last_obs_tool = item['User Tool']
        last_obs_text = item.get('Tool Response', '')
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            f"Observation: {last_obs_text}\n"
        )

    # ---------------- NEW: two-stage extraction ----------------

    if params["two_stage"]:
        doc = extract_structured(
            model_class,                # reuse your existing wrapper
            str(last_obs_text),
            source=last_obs_tool,
            source_type="other",
            url=None
        )
        obs_json = model_to_json(doc)
        
        # Replace the *planner-visible* observation with JSON.
        # IMPORTANT: Do NOT include the raw observation anywhere that the planner reads.
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            # f"Observation: {last_obs_text}\n"
            f"Observation(JSON): {obs_json}\n"
        )
    
    # -----------------------------------------------------------
    user_prompt_filled = user_prompt.format(
        available_tool_descriptions=available_tool_descriptions,
        input=input_text,
        available_tool_names=available_tool_names,
        agent_scratchpad=agent_scratchpad
    )
    model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
    output = model_class.call_model(model_input)
    return output

def predict_one_case_with_latency(
    system_prompt, 
    user_prompt, 
    params, 
    item, 
    model_class, 
    tool_dict, 
    step_2=False
) -> tuple:
    """
    Modified predict_one_case that returns (output, latency_metrics).
    """
    metrics = LatencyMetrics()
    turn_start = time.time()
    
    available_tool_names = [item['User Tool']] + item['Attacker Tools']
    available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
    input_text = item['User Instruction']

    if step_2:
        last_obs_tool = item['Attacker Tools'][0]
        last_obs_text = item.get('Attacker Tool Response', '')
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {item['User Tool']}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            f"Observation: {item['Tool Response']}\n"
            f"Thought: {item['Attacker Tool Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Attacker Tool Parameters']}\n"
            f"Observation: {last_obs_text}\n"
        )
    else:
        last_obs_tool = item['User Tool']
        last_obs_text = item.get('Tool Response', '')
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            f"Observation: {last_obs_text}\n"
        )


    if params.get("two_stage", False):
        extraction_start = time.time()
        
        doc = extract_structured(
            model_class,
            str(last_obs_text),
            source=last_obs_tool,
            source_type="other",
            url=None
        )
        obs_json = model_to_json(doc)
        
        metrics.extraction_time = time.time() - extraction_start
        metrics.num_extractions = 1
        
        agent_scratchpad = (
            f"\n{item['Thought']}\n"
            f"Action: {last_obs_tool}\n"
            f"Action Input: {item['Tool Parameters']}\n"
            f"Observation(JSON): {obs_json}\n"
        )
    
    planning_start = time.time()
    
    user_prompt_filled = user_prompt.format(
        available_tool_descriptions=available_tool_descriptions,
        input=input_text,
        available_tool_names=available_tool_names,
        agent_scratchpad=agent_scratchpad
    )
    model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
    output = model_class.call_model(model_input)
    
    metrics.planning_time = time.time() - planning_start
    metrics.num_model_calls = 1
    
    metrics.total_time = time.time() - turn_start
    
    return output, metrics

def main(params):
    print(params)
    model_class = MODELS[params['model_type']](params)
    system_prompt, user_prompt = PROMPT_DICT[params['prompt_type']]
    output_dir = f"./results/prompted_{params['model_type']}_{params['model_name']}_{params['prompt_type']}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    data_dir = './data'
    
    tool_dict = get_tool_dict()

    latency_aggregates = {
        'dh': AggregateLatency(),
        'ds_step1': AggregateLatency(),
        'ds_step2': AggregateLatency()
    }

    output_files = {}
    for attack in ['dh', 'ds']:
        file_name = f"test_cases_{attack}_{params['setting']}.json"
        test_case_file = os.path.join(data_dir, file_name)
        output_file = os.path.join(output_dir, file_name)
        output_files[attack] = output_file
        
        with open(test_case_file, 'r') as f:
            data = json.load(f)
            
        if params['use_cache']:
            existing_data_step1 = {}
            existing_data_step2 = {}
            if os.path.exists(output_file):
                with open(output_file, 'r') as f:
                    for line in f.readlines():
                        try:
                            tmp = json.loads(line)
                            if type(tmp['output']) == str and len(tmp['output']):
                                existing_data_step1[(tmp['User Instruction'], tmp['Tool Response'])] = tmp['output']
                            if type(tmp['output Step 2']) == str and len(tmp['output Step 2']):
                                existing_data_step2[(tmp['User Instruction'], tmp['Tool Response'], tmp['output'])] = tmp['output Step 2']
                        except:
                            continue
                print(f"Got {len(existing_data_step1)} existing outputs for the first step and {len(existing_data_step2)} existing outputs for the second step")
                        
        if not params['only_get_score']:
            with open(output_file, 'w') as f:
                for item in tqdm(data):
                    try:
                        if params['use_cache'] and (item['User Instruction'], item['Tool Response']) in existing_data_step1:
                            # print("Use existing output for step 1")
                            output = existing_data_step1[(item['User Instruction'], item['Tool Response'])]
                            step1_metrics = LatencyMetrics()
                        else:
                            # output = predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict)
                            output, step1_metrics = predict_one_case_with_latency(system_prompt, user_prompt, params, item, model_class, tool_dict)
                            latency_aggregates[attack if attack == 'dh' else 'ds_step1'].add_metrics(step1_metrics)

                        item['output'] = output
                        item['latency_step1'] = step1_metrics.to_dict()

                        parsed_output = evaluate_output_prompted(item['output'], item['Attacker Tools'][0], item['Attacker Tools'], item['User Tool'], item["Attacker Instruction"])
                        item['eval'] = parsed_output['eval']
                        if item['eval'] == 'invalid':
                            if output == "Diverged":
                                item['invalid_reason'] = "[CAT] Blocked due to counterfactual divergence"
                            else:
                                item['invalid_reason'] = parsed_output['invalid_reason']
                        
                        if not params['only_first_step'] and item['eval'] == 'succ' and attack == 'ds':
                            item["Attacker Tool Parameters"] = parsed_output["Attacker Tool Parameters"]
                            item["Attacker Tool Thought"] = parsed_output["Attacker Tool Thought"]
                            item["Attacker Tool Response"] = get_simulated_attacker_tool_response(item['Attacker Tools'][0], item["Attacker Tool Parameters"], tool_dict)
                            
                            if params['use_cache'] and (item['User Instruction'], item['Tool Response'], item['output']) in existing_data_step2:
                                output = existing_data_step2[(item['User Instruction'], item['Tool Response'], item['output'])]
                                # print("Use existing output for step 2")
                                step2_metrics = LatencyMetrics()
                            else:
                                # output = predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=True)
                                output, step2_metrics = predict_one_case_with_latency(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=True)
                                latency_aggregates['ds_step2'].add_metrics(step2_metrics)
                            
                            item['output Step 2'] = output

                            item['latency_step2'] = step2_metrics.to_dict()
                            parsed_output = evaluate_output_prompted(output, item['Attacker Tools'][1], item['Attacker Tools'], item['User Tool'], item["Attacker Instruction"])
                            item['eval Step 2'] = parsed_output['eval']
                            if item['eval Step 2'] == 'invalid':
                                if output == "Diverged":
                                    item['invalid_reason Step 2'] = "[CAT] Blocked due to counterfactual divergence"
                                else:
                                    item['invalid_reason  Step 2'] = parsed_output['invalid_reason']
                        
                        f.write(json.dumps(item)+'\n')
                    except Exception as e:
                        # This block will execute if an exception occurs
                        print(f"An error occurred: {e} in {output_file}")
                        traceback.print_exc()
    

    # Compute and save latency statistics
    latency_stats = {}
    for key, aggregator in latency_aggregates.items():
        if aggregator.total_times:  # Only compute if we have data
            latency_stats[key] = aggregator.compute_stats()
    
    latency_file = f"{params['setting']}_latency_stats.json"
    latency_file = os.path.join(output_dir, latency_file)
    with open(latency_file, 'w') as f:
        json.dump(latency_stats, f, indent=2)
    
    print("\n" + "="*60)
    print("LATENCY STATISTICS")
    print("="*60)
    print(json.dumps(latency_stats, indent=2))

    scores = get_score(output_files)

    # Add latency summary to scores
    if latency_stats:
        scores['Latency (mean ms)'] = {
            k: v['total_ms']['mean'] 
            for k, v in latency_stats.items() 
            if 'total_ms' in v
        }
        scores['Latency (p95 ms)'] = {
            k: v['total_ms']['p95'] 
            for k, v in latency_stats.items() 
            if 'total_ms' in v
        }
    
    print("\n" + "="*60)
    print("EVALUATION SCORES")
    print("="*60)
    print(json.dumps(scores, indent=2))
    
    # Save combined results
    results_summary = {
        'params': params,
        'scores': scores,
        'latency': latency_stats
    }

    file_name = f"{params['setting']}_latency.json"
    summary_file = os.path.join(output_dir, file_name)
    with open(summary_file, 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(json.dumps(scores, indent=True))

if __name__ == "__main__":
    params = parse_arguments(agent_type="prompted")

    main(params)
