import argparse
import json
from pathlib import Path

import numpy as np
if not hasattr(np, 'object'):
    np.object = object
import torch

from metrics import evaluate
from models.model import Model
from utils import Dataset, load_priors, load_sparse, read_config, seed_everything


def predict(model, data):
    model.eval()
    outputs = []
    with torch.no_grad():
        for visits, lengths, _ in data:
            outputs.append(model(visits, lengths).sigmoid().cpu().numpy())
    return np.vstack(outputs)


def main():
    parser = argparse.ArgumentParser(description='Train or evaluate ECST.')
    parser.add_argument('--config', default='configs/vehicle_qwen25.json')
    parser.add_argument('--data-root', default='data/vehicle')
    parser.add_argument('--output', default='outputs/ecst_seed50')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument(
        '--f1-mode', choices=['oracle', 'threshold'], default=None,
        help='Override the W-F1 mode for validation and testing. Defaults to threshold for validation and oracle for testing.',
    )
    parser.add_argument('--prediction-head', choices=['linear', 'adaptive'], default=None)
    args = parser.parse_args()

    if args.mode == 'eval' and not args.checkpoint:
        parser.error('--checkpoint is required in eval mode')

    config = read_config(args.config)
    if args.seed is not None:
        config['seed'] = args.seed
    if args.epochs is not None:
        config['epochs'] = args.epochs

    seed_everything(config['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    default_head = 'linear' if config.get('dataset') == 'vehicle' else 'adaptive'
    prediction_head = args.prediction_head or config.get('prediction_head', default_head)
    test_f1_mode = args.f1_mode or 'oracle'
    f1_mode = test_f1_mode
    if args.mode == 'train':
        f1_mode = args.f1_mode or config.get('f1_mode', 'threshold')
    if args.mode == 'eval':
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model_weights = state['model_state_dict']
        if 'prediction_head.weight' in model_weights:
            checkpoint_head = 'linear'
        elif 'prediction_head.proj.weight' in model_weights:
            checkpoint_head = 'adaptive'
        else:
            parser.error('cannot identify the prediction head in --checkpoint')
        if args.prediction_head is not None and args.prediction_head != checkpoint_head:
            parser.error(f'--checkpoint uses the {checkpoint_head} prediction head')
        prediction_head = checkpoint_head

    config['prediction_head'] = prediction_head
    config['f1_mode'] = f1_mode
    config['f1_threshold'] = 0.5 if f1_mode == 'threshold' else None

    standard = Path(args.data_root) / 'standard'
    train_y = load_sparse(standard / 'train/code_y.npz')
    frequency = train_y.sum(0)
    base_rates = train_y.mean(0)
    priors = load_priors(args.data_root)

    model = Model(
        priors[0].shape[0],
        *priors,
        base_rates=base_rates,
        dropout=config['dropout'],
        prediction_head=config['prediction_head'],
    ).to(device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    if args.mode == 'train':
        train_ds = Dataset(standard / 'train', config['batch_size'], device, shuffle=True)
        valid_ds = Dataset(standard / 'valid', config['batch_size'], device)

        head_params = []
        backbone_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if (config['prediction_head'] == 'adaptive'
                    and name.startswith('prediction_head.')
                    and not name.startswith('prediction_head.proj.')):
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = []
        if head_params:
            param_groups.append({'params': head_params, 'lr': config.get('head_learning_rate', 5e-3), 'weight_decay': 1e-4})
        param_groups.append({'params': backbone_params, 'lr': config['learning_rate'], 'weight_decay': config['weight_decay']})
        optimizer = torch.optim.AdamW(param_groups)

        best = -1.0
        history = []
        for epoch in range(1, config['epochs'] + 1):
            model.train()
            for visits, lengths, labels in train_ds:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(visits, lengths), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
            train_ds.on_epoch_end()
            metrics = evaluate(valid_ds.labels, predict(model, valid_ds), frequency, f1_mode=f1_mode)
            history.append({'epoch': epoch, **metrics})
            print(history[-1], flush=True)
            if metrics['W-F1'] > best:
                best = metrics['W-F1']
                torch.save(
                    {'epoch': epoch, 'model_state_dict': model.state_dict(), 'best_f1': best, 'f1_mode': f1_mode},
                    output / 'best_checkpoint.pt',
                )
            (output / 'validation.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        state = torch.load(output / 'best_checkpoint.pt', map_location=device, weights_only=True)

    model.load_state_dict(state['model_state_dict'], strict=True)

    test_ds = Dataset(standard / 'test', config['batch_size'], device)
    scores = predict(model, test_ds)
    result = {
        'epoch': state['epoch'],
        'f1_mode': test_f1_mode,
        'f1_threshold': 0.5 if test_f1_mode == 'threshold' else None,
        **evaluate(test_ds.labels, scores, frequency, f1_mode=test_f1_mode),
    }
    np.savez_compressed(output / 'test_predictions.npz', scores=scores, labels=test_ds.labels)
    (output / 'test_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result, flush=True)


if __name__ == '__main__':
    main()
