import torch
import torch.nn as nn
import torch.nn.functional as F
from models import VGG, ResNet, ResNext
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

criterion = torch.nn.CrossEntropyLoss()
def train(model, args, device, writer):
    '''
    Model training function
    input: 
        model: linear classifier or full-connected neural network classifier
        args: configuration
    '''
    class AddGaussianNoise(object):
        def __init__(self, mean=0., std=0.05):
            self.mean = mean
            self.std = std
        def __call__(self, tensor):
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
    
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    # create dataset, data augmentation
    # dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.Compose([
    #     transforms.RandomCrop(32, padding=4),
    #     transforms.RandomHorizontalFlip(),
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    # ]))
    dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    # create dataloader
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2)
    # create optimizer
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)
    else:
        raise ValueError("Invalid optimizer")
    # add warmup, base_lr = 0.1
    # create scheduler 
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        raise ValueError("Invalid scheduler")
    # ctreat summary writer
    # writer = SummaryWriter()
    model.train()
    for epoch in range(args.epochs):
        # train
        train_loss = 0.0
        train_acc = 0.0
        train_len = 0
        warmup_epochs = 5
        
        base_lr = 0.01
        
        if epoch < warmup_epochs:
            lr = base_lr * (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        else:
            scheduler.step()
        for i, data in enumerate(dataloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            # zero the parameter gradients
            optimizer.zero_grad()
            # forward
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            train_loss += loss.item() * inputs.size(0)
            train_acc += (outputs.argmax(1) == labels).sum().item()
            train_len += inputs.size(0)
            # backward
            loss.backward()
            # optimize
            optimizer.step()
        # scheduler adjusts learning rate
        # scheduler.step()
        train_loss /= train_len
        train_acc /= train_len
        # test
        test_loss, test_acc = test(model, args, device)
        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | "
            f"test_acc={test_acc:.4f}"
        )

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/test", test_loss, epoch)
        writer.add_scalar("Accuracy/test", test_acc, epoch)

    # save checkpoint (Tutorial: https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)
    torch.save(model.state_dict(), f"./{args.model}_{args.optimizer}_{args.scheduler}_{args.epochs}.pth")

@torch.no_grad()
def test(model, args, device):
    '''
    input: 
        model: linear classifier or full-connected neural network classifier
        args: configuration
    '''
    transform0 = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    # load checkpoint (Tutorial: https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)
    # create testing dataset
    dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.Compose([
        transforms.ToTensor(),
        transform0,
    ]))
    # create dataloader
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=2)
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total
        
    # test
        # forward

if __name__ == '__main__':
    import argparse
    args = argparse.Namespace(
        train=True,
        model="ResNext",
        optimizer="sgd",
        scheduler="cosine",
        epochs = 40
    )
    # parser = argparse.ArgumentParser(description='The configs')
    # parser.add_argument("--model", default="VGG",
    #                     choices=["VGG", "ResNet", "ResNext"])
    # parser.add_argument("--optimizer", default="adamw",
    #                     choices=["adamw", "sgd"])
    # parser.add_argument("--scheduler", default="cosine",
    #                     choices=["step", "cosine"])
    # parser.add_argument("--epochs", default=100, type=int)
    # parser.add_argument("--train", default = True)
    # args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    log_dir = f"runs/{args.model}_{args.optimizer}_{args.scheduler}_{args.epochs}"
    writer = SummaryWriter(log_dir)

    def weights_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        
    # train / test
    if args.model == "VGG":
        model = VGG()
    elif args.model == "ResNet":
        model = ResNet()
        model.apply(weights_init)
    elif args.model == "ResNext":
        model = ResNext()
        model.apply(weights_init)
    model.to(device)
    if args.train :
        train(model, args, device, writer)
    else:
        try:
            model.load_state_dict(torch.load(
                f"./{args.model}_{args.optimizer}_{args.scheduler}_{args.epochs}.pth",
                map_location=device
            ))
            loss, acc = test(model, args, device)
            print(f"Test loss: {loss:.4f} | Test acc: {acc:.4f}")
            
        except Exception as e:
            print(e)

