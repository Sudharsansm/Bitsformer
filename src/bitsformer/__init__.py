"""Bitsformer: a modular architecture and model-development library.

Layer 1  core  attention  patch  memory  encoder  decoder
Layer 2  models  vision  audio  multimodal
Layer 3  training  inference  evaluation  deploy
"""
__version__ = "0.1.0"

from .models.auto import TASKS, AutoConfig, AutoForTask, AutoLM, AutoModel, register_model
from .memory.cache import BitsformerCache
from .multimodal.byte_media import ByteMediaCollator, audio_to_bytes, bytes_to_audio, generate_bytes, generate_image, image_to_bytes
from .inference.chat_format import ChatCollator, chat, encode_chat
from .core.config import BitsformerConfig, DenseConfig, PatcherConfig
from .training.data import ByteDataset, Seq2SeqCollator, read_documents
from .inference.decoding import beam_search, generate_many, stream
from .inference.easy import create, generate, load, patches, pipeline
from .inference.generation import speculative_generate
from .training.lora import apply_lora, load_adapter, merge_lora, save_adapter
from .core.moe import MoEFeedForward
from .audio.speech import BitsformerForTextToSpeech
from .models.structured import BitsformerForDecision, BitsformerForTabular, BitsformerForTimeSeriesForecasting
from .multimodal.vision_chat import BitsformerForVisionChat
from .vision.dense import BitsformerForImageSegmentation, BitsformerForObjectDetection
from .deploy.quantization import model_nbytes, quantize_weights
from .audio.classification import BitsformerForAudioClassification
from .encoder.media import MediaEncoder
from .multimodal.media_text import BitsformerForImageToText, BitsformerForSpeechToText, BitsformerForVideoToText
from .vision.classification import BitsformerForImageClassification, BitsformerForVideoClassification
from .core.model import BitsformerModel
from .core.outputs import ModelOutput
from .models.dense import DenseLM, DenseModel
from .models.language import BitsformerLM
from .models.seq2seq import BitsformerForConditionalGeneration
from .patch.patcher import Patcher
from .patch.boundaries import calibrate_threshold
from .training.preference import DPOTrainer
from .core.presets import get_config, list_presets
from .training.collators import ClassificationCollator, EmbeddingCollator, MaskedLMCollator, MultipleChoiceCollator, PreferenceCollator, QuestionAnsweringCollator, TaskDataset, TensorDataset, TokenClassificationCollator, caption_batch, read_jsonl
from .core.outputs import TaskOutput
from .encoder.bidirectional import MASK_ID, BitsformerEncoderModel
from .models.text import BitsformerForMaskedLM, BitsformerForMultipleChoice, BitsformerForQuestionAnswering, BitsformerForSentenceEmbedding, BitsformerForSequenceClassification, BitsformerForTokenClassification
from .core.tokenization import ByteTokenizer, SubwordTokenizer
from .training.trainer import DistillationTrainer, Trainer, TrainingArguments

# Transformers-style names
BitsformerForCausalLM = BitsformerLM
ByteTransformerForCausalLM = DenseLM
ByteTransformerConfig = DenseConfig
BytePatcherModel = Patcher
BytePatcherConfig = PatcherConfig
BitsformerTokenizer = ByteTokenizer
BitsformerSeq2SeqLM = BitsformerForConditionalGeneration

from .core.registry import ENCODERS, HEADS, register_encoder, register_head
from .deploy.conversion import convert_precision, from_pytorch, to_pytorch
from .deploy.exporting import export_model
from .models.composed import ComposedModel, build_model
from .core.report import architecture_report
from .simple import Bitsformer, tasks
from .core.devices import available_devices, device_report, pick_device
from .training.callbacks import Callback, CSVLogger, EarlyStopping, TensorBoard
from .evaluation.hardware import check_device

from .core.base import PreTrainedModel
from .core.tokenization import BOS_ID, EOS_ID, PAD_ID, SEP_ID
from .evaluation.cost import count_parameters, size_table, training_estimate

# names used by the earlier bitsformer.zip
BitsCache = BitsformerCache
BodyOutput = CausalLMOutput = ModelOutput

from .byte_native import ByteBitsformer, from_bytes, to_bytes
from .core.tokenization import AutoTokenizer
from .models.auto import *  # noqa: F401,F403  (AutoModelFor... classes)
from .models import auto as _auto
