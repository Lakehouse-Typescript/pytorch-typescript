import { nn, optim } from "pytorch-typescript";

export function compareSequences(cases, ref, load, save, check) {
  for (const [tag, kind, opts, lengths] of cases) {
    const model = new nn[kind](3, 5, {
      dtype: opts.dtype,
      bias: opts.bias,
      numLayers: opts.num_layers,
      batchFirst: opts.batch_first,
      bidirectional: opts.bidirectional,
      projSize: opts.proj_size,
      nonlinearity: opts.nonlinearity,
    });
    model.loadStateDict(load(tag));
    const get = (name) => ref[tag + "." + name];
    const inputs = ["x", "h", "c"].filter((name) => get(name));
    const args = inputs.map((name) => get(name).requiresGrad_());
    const result = lengths
      ? model.forwardPadded(args[0], lengths, ...args.slice(1))
      : model.forwardWithState
        ? model.forwardWithState(...args)
        : { hidden: model.forward(...args) };
    let loss;
    for (const name of ["output", "hidden", "cell"]) {
      if (!get(name)) continue;
      check(tag + " " + kind + " " + name, result[name], get(name));
      const term = result[name].mul(get(name + "Seed")).sum();
      loss = loss ? loss.add(term) : term;
    }
    loss.backward();
    for (const name of inputs)
      check(tag + " " + kind + " " + name + " gradient", get(name).grad, get(name + "Grad"));
    for (const [name, p] of model.namedParameters())
      check(tag + " " + kind + " " + name, p.grad, get("grad." + name));
    new optim.SGD(model.parameters(), { lr: 0.025 }).step();
    save(tag + ".updated", model.stateDict());
  }
}
