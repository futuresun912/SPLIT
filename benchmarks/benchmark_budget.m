function results = benchmark_budget(name,folder,seeds,controls)
%BENCHMARK_BUDGET Compare SPLIT1 refits at 60%, 80% and full input width.
%   Run setup_SPLIT from the repository root first. Use 'caltech', 'object',
%   'mirflickr' or 'nus-scene' for the study in docs/TRADEOFF.md. Optional
%   controls=true also fits the previous sparse and full-width pipelines
%   and a matched random subset. Labels cover 30% of the groups.
if nargin<3, seeds = 42521:42525; end
if nargin<4, controls = false; end
validateattributes(seeds,{'numeric'},{'vector','real','integer','positive','<',2^32,'nonempty'});
validateattributes(controls,{'logical'},{'scalar'});
state = rng;
restore = onCleanup(@() rng(state)); %#ok<NASGU>
[X,Y,groups] = split_dataset(name,folder);
width = cellfun('size',X,2);
budgets = floor(sum(width)*[60 80 100]/100);
rows = @(idx) cellfun(@(x)x(idx,:),X,'UniformOutput',false);
G = max(groups);
results = struct([]);
for i = 1:numel(seeds)
    seed = double(seeds(i));
    rng(seed,'twister');
    [~,perm] = sort(rand(G,1));
    rank = zeros(G,1);
    rank(perm) = (1:G).';
    [pos,idx] = sort(rank(groups(:)));
    tr = idx(pos<=floor(.3*G));
    va = idx(pos>floor(.6*G) & pos<=floor(.8*G));
    te = idx(pos>floor(.8*G));
    [~,q,fits] = SPLIT_budget(rows(tr),Y(tr,:),rows(va),Y(va,:),budgets);
    results(i).seed = seed;
    results(i).report = q;
    results(i).selected = q.selected;
    for j = 1:numel(fits)
        r = evaluate(fits{j},rows(te),Y(te,:));
        assert(r.inputs==budgets(j));
        results(i).refit(j) = r;
        fprintf('%s %d %d/%d AUC %.6f ACC %.6f auto %d\n', ...
            name,seed,r.inputs,sum(width),r.auc,r.acc,j==q.selected);
    end
    if controls
        for j = 1:2
            opts = struct('maxFeatures',budgets(j));
            m = SPLIT_sparse(rows(tr),Y(tr,:),rows(va),Y(va,:),opts);
            results(i).guarded(j) = evaluate(m,rows(te),Y(te,:));
        end
        m = SPLIT_performance(rows(tr),Y(tr,:),rows(va),Y(va,:));
        results(i).released = evaluate(m,rows(te),Y(te,:));
        % Match the 60% refit's raw column count separately in each view.
        rng(mod(seed+10000,2^32),'twister');
        cols = cell(size(X));
        for j = 1:numel(X)
            [~,order] = sort(rand(1,width(j)));
            cols{j} = sort(order(1:numel(fits{1}.columns{j})));
        end
        subset = @(idx) cellfun(@(x,c)x(idx,c),X,cols,'UniformOutput',false);
        m = SPLIT_performance(subset(tr),Y(tr,:),subset(va),Y(va,:),'compact');
        m.columns = cols;
        m.originalWidth = width;
        results(i).random60 = evaluate(m,rows(te),Y(te,:));
    end
end
end

function r = evaluate(m,X,Y)
[labels,scores] = SPLIT_predict(m,X);
inputs = sum(cellfun('size',X,2));
if isfield(m,'columns')
    small = cellfun(@(x,c)x(:,c),X,m.columns,'UniformOutput',false);
    inputs = sum(cellfun('size',small,2));
    [lab,s] = SPLIT_predict(m,small,'selected');
    assert(isequal(labels,lab) && isequal(scores,s));
end
[auc,acc,metrics] = split_metrics(Y,scores,m.threshold);
r = struct('inputs',inputs,'auc',auc,'acc',acc,'macroF1',metrics.macroF1, ...
    'profile',m.map.name,'iteration',m.iteration);
end
