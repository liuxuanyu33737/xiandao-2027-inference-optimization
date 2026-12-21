from prune_fit import PLANS,main
if __name__=="__main__":
    PLANS.clear()
    PLANS.update(bridge96={"bridge":96},bridge80={"bridge":80})
    main()
