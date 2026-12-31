# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import re
import os
import uuid
import subprocess
import tempfile
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import math

import torch
import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import multiprocessing
from concurrent.futures import TimeoutError
import cairosvg

# CLIP imports
from transformers import CLIPProcessor, CLIPModel

# ============================================================================
# Configuration
# ============================================================================
NUM_RENDER_PROCESS = 32  # 并行渲染进程数
RENDER_TIMEOUT = 10  # 每个渲染任务的超时时间（秒）
CLIP_BATCH_SIZE = 64  # CLIP 计算相似度时的批次大小

# 创建临时文件目录
script_path = Path(__file__).resolve()
current_dir = script_path.parent
parent_parent_dir = current_dir.parent.parent
TEMP_DIR = parent_parent_dir / 'temp_images'
TEMP_DIR.mkdir(exist_ok=True)

print(f"[CONFIG] Temporary directory: {TEMP_DIR}")
print(f"[CONFIG] Number of render processes: {NUM_RENDER_PROCESS}")
print(f"[CONFIG] Render timeout: {RENDER_TIMEOUT}s")

# ============================================================================
# Load CLIP Model
# ============================================================================
print("[INIT] Loading CLIP model...")
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-large-patch14")
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).cuda()
clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

# 如果有多GPU，使用 DataParallel
if torch.cuda.device_count() >= 2:
    print(f"[INIT] Using {torch.cuda.device_count()} GPUs for CLIP model")
    clip_model = torch.nn.DataParallel(clip_model, device_ids=list(range(torch.cuda.device_count())))

clip_model.eval()
print("[INIT] CLIP model loaded successfully")

# ============================================================================
# Helper Functions
# ============================================================================

def extract_code_from_response(language_name: str, response: str) -> Tuple[str, List[str]]:
    """
    从模型的响应中提取代码块

    Args:
        language_name: 编程语言名称 (python 或 svg)
        response: 模型的完整响应文本

    Returns:
        (language_name, list_of_code_blocks)
    """
    if not language_name:
        return (None, [])

    # 匹配 _name ... ``` 格式的代码块
    pattern = re.compile(rf"```{language_name}\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(response)

    print(f"[EXTRACT] Found {len(matches)} {language_name} code block(s) in response")

    return (language_name, matches)


def is_valid_image(filepath: str, max_pixels: int = 83000000) -> bool:
    """
    验证图片文件是否有效

    Args:
        filepath: 图片文件路径
        max_pixels: 允许的最大像素数

    Returns:
        bool: 图片是否有效
    """
    if not filepath or not os.path.isfile(filepath):
        print(f"[VALIDATION] File does not exist: {filepath}")
        return False

    try:
        with Image.open(filepath) as img:
            width, height = img.size
            if width * height > max_pixels:
                print(f"[VALIDATION] Image size ({width}x{height}) exceeds max pixels ({max_pixels})")
                return False
            if width == 0 or height == 0:
                print(f"[VALIDATION] Image has zero dimension: {width}x{height}")
                return False
            img.verify()

        # 再次打开检查是否能正常加载
        with Image.open(filepath) as img:
            img.load()

        return True
    except (IOError, SyntaxError, UnidentifiedImageError) as e:
        print(f"[VALIDATION] Invalid or corrupt image file at '{filepath}': {e}")
        return False
    except Exception as e:
        print(f"[VALIDATION] Unexpected error validating image '{filepath}': {e}")
        return False


# ============================================================================
# Rendering Functions
# ============================================================================

def render_python_code(code: str, save_path: str) -> Tuple[bool, str]:
    """
    渲染 Python 代码生成的图片

    支持多种绘图库：matplotlib, plotly, rdkit, indigo 等

    Args:
        code: Python 代码字符串
        save_path: 保存图片的路径

    Returns:
        (success: bool, message: str)
    """
    print(f"[RENDER-PYTHON] Starting render, output: {save_path}")

    # 创建临时 Python 文件
    temp_py_file = os.path.join(tempfile.gettempdir(), f"{Path(save_path).stem}_{uuid.uuid4().hex[:8]}.py")

    # 修改代码以保存到指定路径
    modified_code = code

    try:
        # 检测使用的库并修改保存路径
        if "rdkit" in code.lower():
            pattern = r'(drawer\.WriteDrawingText\s*\()(.*?)(\))'
            replacement = fr'\1"{save_path}"\3'
            modified_code = re.sub(pattern, replacement, code)
            print("[RENDER-PYTHON] Detected RDKit library")

        elif "indigo" in code.lower():
            pattern = r'(renderer\.renderToFile\s*\(\s*[^,]+,\s*)(.*?)(\))'
            replacement = fr'\1"{save_path}"\3'
            modified_code = re.sub(pattern, replacement, code)
            print("[RENDER-PYTHON] Detected Indigo library")

        elif "fig.write_image" in code:
            pattern = r'(fig\.write_image\s*\()([\'"].*?[\'"]|[a-zA-Z0-9_]+)'
            modified_code = re.sub(pattern, f'\\1r"{save_path}"', code)
            print("[RENDER-PYTHON] Detected Plotly (fig.write_image)")

        elif "fig.savefig" in code:
            pattern = r'(fig\.savefig\s*\()([\'"].*?[\'"]|[a-zA-Z0-9_]+)'
            modified_code = re.sub(pattern, f'\\1r"{save_path}"', code)
            print("[RENDER-PYTHON] Detected Matplotlib (fig.savefig)")

        elif "fig.show()" in code:
            modified_code = code.replace("fig.show()", f'fig.savefig(r"{save_path}")\n')
            print("[RENDER-PYTHON] Replaced fig.show() with savefig")

        elif "plt.savefig" in code:
            pattern = r'(plt\.savefig\s*\()([\'"].*?[\'"]|[a-zA-Z0-9_]+)'
            modified_code = re.sub(pattern, f'\\1r"{save_path}"', code)
            print("[RENDER-PYTHON] Detected Matplotlib (plt.savefig)")

        elif "plt.show()" in code:
            modified_code = code.replace("plt.show()", f'plt.savefig(r"{save_path}")\n')
            print("[RENDER-PYTHON] Replaced plt.show() with savefig")

        else:
            # 如果没有检测到保存命令，添加一个
            modified_code += f'\n\nimport matplotlib.pyplot as plt\nplt.savefig(r"{save_path}")\n'
            print("[RENDER-PYTHON] No save command found, appending plt.savefig")

        # 保存修改后的代码
        with open(temp_py_file, 'w', encoding='utf-8') as f:
            f.write(modified_code)

        # 执行 Python 代码
        result = subprocess.run(
            [sys.executable, temp_py_file],
            capture_output=True,
            text=True,
            timeout=RENDER_TIMEOUT,
            check=False,
            cwd=tempfile.gettempdir()  # 在临时目录中执行
        )

        # 检查执行结果
        if result.returncode == 0 and os.path.exists(save_path):
            file_size = os.path.getsize(save_path)
            print(f"[RENDER-PYTHON] ✓ Success! File size: {file_size} bytes")
            return True, "Success: Image rendered."
        else:
            error_msg = result.stderr if result.stderr else result.stdout
            if not error_msg:
                error_msg = "Unknown error during script execution."
            print(f"[RENDER-PYTHON] ✗ Failed: {error_msg[:200]}")
            return False, f"Failed to render image. Error: {error_msg}"

    except subprocess.TimeoutExpired:
        print(f"[RENDER-PYTHON] ✗ Timeout after {RENDER_TIMEOUT}s")
        return False, f"Failed to render image: Timeout after {RENDER_TIMEOUT}s."

    except Exception as e:
        print(f"[RENDER-PYTHON] ✗ Exception: {type(e).__name__}: {e}")
        return False, f"Failed to render image with exception: {str(e)}"

    finally:
        # 清理临时文件
        if os.path.exists(temp_py_file):
            try:
                os.remove(temp_py_file)
            except:
                pass


def render_svg_code(code: str, save_path: str) -> Tuple[bool, str]:
    """
    渲染 SVG 代码为 PNG 图片

    Args:
        code: SVG 代码字符串
        save_path: 保存图片的路径

    Returns:
        (success: bool, message: str)
    """
    print(f"[RENDER-SVG] Starting render, output: {save_path}")

    if not save_path.lower().endswith('.png'):
        save_path += '.png'

    try:
        # 检查 SVG 代码是否包含基本的 SVG 标签
        if '<svg' not in code.lower():
            print("[RENDER-SVG] ✗ No <svg> tag found in code")
            return False, "Render failed: No <svg> tag found in code"

        # 使用 cairosvg 渲染
        cairosvg.svg2png(
            bytestring=code.encode('utf-8'),
            write_to=save_path,
            output_width=512,  # 增加输出分辨率以提高质量
            output_height=512,
            background_color="white"
        )

        # 验证输出文件
        if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
            file_size = os.path.getsize(save_path)
            print(f"[RENDER-SVG] ✓ Success! File size: {file_size} bytes")
            return True, "Success: Image rendered."
        else:
            print("[RENDER-SVG] ✗ Output file is empty or not created")
            return False, "Render failed: Empty output file"

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"[RENDER-SVG] ✗ Failed: {error_msg}")
        return False, f"Render failed: {error_msg}"


# ============================================================================
# CLIP Similarity Calculation
# ============================================================================

def calculate_clip_similarity_batch(
    original_images: List[Image.Image],
    generated_image_paths: List[str]
) -> List[float]:
    """
    使用 CLIP 计算原始图片和生成图片之间的相似度（批量处理）

    Args:
        original_images: 原始图片列表 (PIL Image)
        generated_image_paths: 生成图片的路径列表

    Returns:
        相似度分数列表，范围 [0, 1]
    """
    if not original_images or not generated_image_paths:
        return []

    print(f"[CLIP] Calculating similarity for {len(original_images)} image pairs...")

    similarities = []

    with torch.inference_mode():
        # 加载生成的图片
        generated_images = []
        for img_path in generated_image_paths:
            try:
                img = Image.open(img_path).convert('RGB')
                generated_images.append(img)
            except Exception as e:
                print(f"[CLIP] Error loading image {img_path}: {e}")
                similarities.append(0.0)
                continue

        if len(generated_images) != len(original_images):
            print(f"[CLIP] Warning: Mismatch in image counts")
            return [0.0] * len(original_images)

        # 将原始图片转换为 RGB（如果需要）
        original_images_rgb = [img.convert('RGB') if img.mode != 'RGB' else img
                               for img in original_images]

        # 使用 CLIP processor 处理图片
        try:
            # 处理原始图片
            original_inputs = clip_processor(
                images=original_images_rgb,
                return_tensors="pt",
                padding=True
            ).to('cuda')

            # 处理生成的图片
            generated_inputs = clip_processor(
                images=generated_images,
                return_tensors="pt",
                padding=True
            ).to('cuda')

            # 获取图片特征
            if isinstance(clip_model, torch.nn.DataParallel):
                original_features = clip_model.module.get_image_features(**original_inputs)
                generated_features = clip_model.module.get_image_features(**generated_inputs)
            else:
                original_features = clip_model.get_image_features(**original_inputs)
                generated_features = clip_model.get_image_features(**generated_inputs)

            # 归一化特征
            original_features = original_features / original_features.norm(dim=-1, keepdim=True)
            generated_features = generated_features / generated_features.norm(dim=-1, keepdim=True)

            # 计算余弦相似度
            cosine_sim = torch.sum(original_features * generated_features, dim=-1)

            # 将相似度从 [-1, 1] 映射到 [0, 1]
            normalized_sim = (cosine_sim + 1) / 2

            similarities = normalized_sim.cpu().tolist()

            print(f"[CLIP] Similarity scores - Mean: {np.mean(similarities):.4f}, "
                  f"Min: {np.min(similarities):.4f}, Max: {np.max(similarities):.4f}")

        except Exception as e:
            print(f"[CLIP] Error during similarity calculation: {e}")
            return [0.0] * len(original_images)

    return similarities


def calculate_visual_rewards_batched(
    visual_inputs: List[Dict],
    batch_size: int = CLIP_BATCH_SIZE
) -> List[float]:
    """
    批量计算视觉奖励（渲染 + CLIP 相似度）

    Args:
        visual_inputs: 包含 language_name, code, image 的字典列表
        batch_size: CLIP 计算时的批次大小

    Returns:
        奖励分数列表
    """
    num_inputs = len(visual_inputs)
    print(f"\n[REWARD] Processing {num_inputs} visual inputs...")

    # 准备渲染任务
    tasks_to_render = []
    for i, item in enumerate(visual_inputs):
        lang = item['language_name']
        code = item['code']

        if lang in ["python", "svg"]:
            unique_id = uuid.uuid4().hex
            output_path = os.path.join(TEMP_DIR, f"generated_{lang}_{unique_id}.png")

            tasks_to_render.append({
                'language': lang,
                'code': code,
                'output_path': output_path,
                'original_image': item['image'],
                'original_index': i
            })

    print(f"[REWARD] {len(tasks_to_render)} tasks ready for rendering")

    # 多进程渲染
    render_results = {}
    all_output_paths = [task['output_path'] for task in tasks_to_render]

    python_success, python_fail = 0, 0
    svg_success, svg_fail = 0, 0

    try:
        print(f"[REWARD] Starting parallel rendering with {NUM_RENDER_PROCESS} processes...")

        with multiprocessing.Pool(processes=NUM_RENDER_PROCESS) as pool:
            async_results = []

            # 提交所有渲染任务
            for task in tasks_to_render:
                lang = task['language']
                if lang == 'python':
                    result = pool.apply_async(
                        render_python_code,
                        args=(task['code'], task['output_path'])
                    )
                elif lang == 'svg':
                    result = pool.apply_async(
                        render_svg_code,
                        args=(task['code'], task['output_path'])
                    )
                else:
                    continue

                async_results.append({'result': result, 'task': task})

            # 收集结果
            print(f"[REWARD] Collecting rendering results...")
            for item in tqdm(async_results, desc="🎨 Rendering"):
                async_result = item['result']
                task = item['task']
                lang = task['language']

                try:
                    success, message = async_result.get(timeout=RENDER_TIMEOUT + 5)
                    render_results[task['output_path']] = (success, message)

                    if success:
                        if lang == 'python':
                            python_success += 1
                        elif lang == 'svg':
                            svg_success += 1
                    else:
                        if lang == 'python':
                            python_fail += 1
                        elif lang == 'svg':
                            svg_fail += 1

                except TimeoutError:
                    render_results[task['output_path']] = (False, "Timeout")
                    if lang == 'python':
                        python_fail += 1
                    elif lang == 'svg':
                        svg_fail += 1

                except Exception as e:
                    render_results[task['output_path']] = (False, str(e))
                    if lang == 'python':
                        python_fail += 1
                    elif lang == 'svg':
                        svg_fail += 1

        print(f"\n[REWARD] Rendering Summary:")
        print(f"  Python - Success: {python_success}, Failed: {python_fail}")
        print(f"  SVG    - Success: {svg_success}, Failed: {svg_fail}")

        # 筛选成功的渲染结果
        successful_originals = []
        successful_generated = []
        successful_indices = []

        for task in tasks_to_render:
            path = task['output_path']
            success, _ = render_results.get(path, (False, "Not processed"))

            if success and is_valid_image(path):
                successful_originals.append(task['original_image'])
                successful_generated.append(path)
                successful_indices.append(task['original_index'])

        print(f"[REWARD] {len(successful_indices)} successfully rendered and validated images")

        # 计算 CLIP 相似度
        clip_scores = []
        if successful_originals:
            num_successful = len(successful_originals)
            num_batches = math.ceil(num_successful / batch_size)

            print(f"[REWARD] Computing CLIP similarities in {num_batches} batch(es)...")

            for i in range(0, num_successful, batch_size):
                batch_idx = i // batch_size + 1
                print(f"[REWARD] Processing CLIP batch {batch_idx}/{num_batches}...")

                start = i
                end = min(i + batch_size, num_successful)

                batch_originals = successful_originals[start:end]
                batch_generated = successful_generated[start:end]

                batch_scores = calculate_clip_similarity_batch(
                    batch_originals,
                    batch_generated
                )

                clip_scores.extend(batch_scores)

                # 打印统计信息
                current_mean = np.mean(clip_scores)
                current_std = np.std(clip_scores)
                print(f"  Batch stats - Mean: {current_mean:.4f}, Std: {current_std:.4f}")

    finally:
        # 清理临时文件
        print("[REWARD] Cleaning up temporary files...")
        for path in all_output_paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    print(f"[REWARD] Error removing {path}: {e}")

    # 构建最终奖励列表
    final_rewards = [0.0] * num_inputs
    for idx, score in zip(successful_indices, clip_scores):
        final_rewards[idx] = score

    print(f"[REWARD] Final rewards - Mean: {np.mean(final_rewards):.4f}, "
          f"Std: {np.std(final_rewards):.4f}, "
          f"Non-zero: {sum(1 for r in final_rewards if r > 0)}/{num_inputs}")

    return final_rewards


# ============================================================================
# Main Compute Function
# ============================================================================

def compute_score(reward_inputs: List[Dict]) -> List[Dict]:
    """
    计算 GRPO 训练的奖励分数

    Args:
        reward_inputs: 输入列表，每个元素包含:
            - problem: 问题描述
            - response: 模型响应
            - multi_modal_data: 包含原始图片的字典

    Returns:
        分数列表，每个元素包含:
            - clip_similarity: CLIP 相似度分数 [0, 1]
            - format_correct: 格式是否正确 (0 或 1)
            - render_success: 渲染是否成功 (0 或 1)
            - overall: 总体分数（仅当渲染成功时等于 clip_similarity）
    """
    if not isinstance(reward_inputs, list):
        raise ValueError("Input must be a list of dictionaries.")

    num_inputs = len(reward_inputs)
    print(f"\n{'='*80}")
    print(f"[MAIN] Starting reward computation for {num_inputs} inputs")
    print(f"{'='*80}\n")

    # 第一阶段：提取代码并检查格式
    print("[STAGE 1] Extracting code and checking format...")
    visual_inputs = []
    format_scores = [0.0] * num_inputs
    indices_with_code = []

    for i, reward_input in enumerate(reward_inputs):
        problem = reward_input.get("problem", "")
        response = reward_input.get("response", "")

        # 确定任务类型（python 或 svg）
        problem_lower = problem.lower()
        if "svg" in problem_lower:
            language_name = "svg"
        else:
            language_name = "python"  # 默认为 python

        print(f"[STAGE 1] Sample {i+1}/{num_inputs}: Detected language = {language_name}")

        # 提取代码
        _, code_blocks = extract_code_from_response(language_name, response)

        if code_blocks:
            format_scores[i] = 1.0
            indices_with_code.append(i)

            # 使用最后一个代码块（通常是最终版本）
            visual_inputs.append({
                "language_name": language_name,
                "code": code_blocks[-1],
                "image": reward_input["multi_modal_data"]["images"][0]
            })
            print(f"[STAGE 1] Sample {i+1}: Format ✓ (found {len(code_blocks)} block(s))")
        else:
            print(f"[STAGE 1] Sample {i+1}: Format ✗ (no code blocks found)")

    print(f"\n[STAGE 1] Summary: {len(visual_inputs)}/{num_inputs} samples have valid code format\n")

    # 第二阶段：渲染和计算 CLIP 相似度
    print("[STAGE 2] Rendering and computing CLIP similarities...")
    clip_scores = [0.0] * num_inputs
    render_success = [0.0] * num_inputs

    if visual_inputs:
        visual_rewards = calculate_visual_rewards_batched(visual_inputs)

        # 将结果映射回原始索引
        for idx, score in zip(indices_with_code, visual_rewards):
            clip_scores[idx] = score
            if score > 0:
                render_success[idx] = 1.0

    print(f"\n[STAGE 2] Summary: {sum(render_success)}/{num_inputs} samples rendered successfully\n")

    # 第三阶段：构建最终结果
    print("[STAGE 3] Building final results...")
    final_results = []

    for i in range(num_inputs):
        result = {
            "clip_similarity": clip_scores[i],  # CLIP 相似度分数
            "format_correct": format_scores[i],  # 格式是否正确
            "render_success": render_success[i],  # 渲染是否成功
            "overall": clip_scores[i]  # 总体分数（就是 CLIP 分数）
        }
        final_results.append(result)

        print(f"[STAGE 3] Sample {i+1}: "
              f"Format={format_scores[i]:.0f}, "
              f"Render={render_success[i]:.0f}, "
              f"CLIP={clip_scores[i]:.4f}")

    # 打印最终统计
    print(f"\n{'='*80}")
    print("[FINAL] Overall Statistics:")
    print(f"  Format Correct:    {sum(format_scores)}/{num_inputs} ({sum(format_scores)/num_inputs*100:.1f}%)")
    print(f"  Render Success:    {sum(render_success)}/{num_inputs} ({sum(render_success)/num_inputs*100:.1f}%)")
    print(f"  CLIP Score (mean): {np.mean(clip_scores):.4f} (std: {np.std(clip_scores):.4f})")
    print(f"  Overall Score:     {np.mean([r['overall'] for r in final_results]):.4f}")
    print(f"{'='*80}\n")

    return final_results
