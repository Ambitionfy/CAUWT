def set_template(args):
    # Set the templates here

    
    if args.template.find('CAUWT') >= 0:
        args.scheduler = 'CosineAnnealingLR'
        args.lr = 0.0002
        args.max_epoch = 300