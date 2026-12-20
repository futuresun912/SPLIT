function [results,evidence] = benchmark_paper(name,folder,seeds,fractions)
%BENCHMARK_PAPER Test SPLIT_performance and the paired landmark control.
% Use caltech, object, mirflickr, nus-scene or nus-scene-native. See docs/COVERAGE.md.
% The second output contains fitted models and predictions for auditing.
% Request it only for a few splits at a time to conserve memory.
if nargin<3, seeds = 42521:42525; end
if nargin<4, fractions = [.1 .2 .3]; end
if ~any(strcmp(name,{'caltech','object','mirflickr','nus-scene','nus-scene-native'}))
    error('SPLIT:Dataset','Unknown paper dataset. See docs/COVERAGE.md.');
end
validateattributes(seeds,{'numeric'},{'vector','real','integer','positive','<',2^32,'nonempty'});
validateattributes(fractions,{'numeric'},{'vector','real','nonempty'});
if ~all(ismember(fractions,[.1 .2 .3]))
    error('SPLIT:Fraction','Choose .1, .2 or .3.');
end
state = rng;
restore = onCleanup(@() rng(state)); %#ok<NASGU>
[X,Y,groups] = split_dataset(name,folder);
G = max(groups);
rows = @(idx) cellfun(@(x) x(idx,:),X,'UniformOutput',false);
results = struct([]);
if nargout>1, evidence = cell(numel(seeds),numel(fractions)); end
for i = 1:numel(seeds)
    seed = double(seeds(i));
    rng(seed,'twister');
    [~,perm] = sort(rand(G,1));
    rank = zeros(G,1);
    rank(perm) = (1:G).';
    [pos,idx] = sort(rank(groups(:)));
    val = idx(pos>floor(.6*G) & pos<=floor(.8*G));
    test = idx(pos>floor(.8*G));
    for j = 1:numel(fractions)
        fraction = double(fractions(j));
        tr = idx(pos<=floor(fraction*G));
        [m,q,b] = SPLIT_performance(rows(tr),Y(tr,:),rows(val),Y(val,:));
        best = q.trace(q.selected);
        assert(best.score>=q.trace(q.reference).score);
        [~,s] = SPLIT_predict(m,rows(test));
        [~,s0] = SPLIT_predict(b,rows(test));
        [a,c] = split_metrics(Y(test,:),s,m.threshold);
        [a0,c0] = split_metrics(Y(test,:),s0,b.threshold);
        results(i,j).seed = seed;
        results(i,j).fraction = fraction;
        results(i,j).auc = a;
        results(i,j).acc = c;
        results(i,j).referenceAUC = a0;
        results(i,j).referenceACC = c0;
        results(i,j).selected = best;
        results(i,j).totalSteps = q.totalSteps;
        if nargout>1
            evidence{i,j} = struct('train',tr,'validation',val,'test',test, ...
                'truth',Y(test,:),'scores',s,'scores0',s0,'model',m, ...
                'reference',b,'report',q);
        end
        fprintf('%s %d %.0f%%  control %.6f %.6f  selected %.6f %.6f\n', ...
            name,seed,100*fraction,a0,c0,a,c);
    end
end
end
