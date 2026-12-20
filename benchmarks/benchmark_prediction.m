function result = benchmark_prediction(name,folder,seeds,nIter,external,fraction,compareRelease)
%BENCHMARK_PREDICTION Paired comparisons on aligned multi-view data.
% Example: r = benchmark_prediction('emotions','data',201:205);
% Each task uses the same training groups (10%, 20% or 30%), validation
% groups (20%) and test groups (20%). Remaining groups are unused.
% For object or object-all, pass true as the fifth argument to also score
% official Test data. Scores are indexed by seed, method, then metric.
% Set compareRelease=true to repeat the entire grid with release updates.
if nargin < 3, seeds = 201:205; end
if nargin < 4, nIter = 500; end
if nargin < 5, external = false; end
if nargin < 6, fraction = .3; end
if nargin < 7, compareRelease = false; end
if ~isscalar(fraction) || ~ismember(fraction,[.1 .2 .3])
    error('SPLIT:Fraction','Use .1, .2 or .3.');
end
if isempty(seeds) || ~isnumeric(seeds) || ~isreal(seeds) || ~isvector(seeds) || ...
        any(~isfinite(seeds) | seeds < 1 | seeds >= 2^32 | seeds ~= fix(seeds))
    error('SPLIT:Seeds','Use a vector of integer seeds in 1..2^32-1.');
end
oldPath = path;
oldState = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldState)); %#ok<NASGU>
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'utils'));
if strcmpi(name,'object-test')
    error('SPLIT:Dataset','Reserve object-test for external evaluation.');
end
[X,Y,g] = split_dataset(name,folder);
g = g(:);
G = max(g);
if external
    assert(any(strcmpi(name,{'object','object-all'})),'External test requires NUS-Object.');
    [Xe,Ye] = split_dataset('object-test',folder);
    unseen = ~ismember([Xe{:}],[X{:}],'rows');
    Xe = rows(Xe,unseen);
    Ye = Ye(unseen,:);
    positive = any(Ye>0,2);
    fprintf('Official Test: %d unseen rows, %d with a retained label.\n',sum(unseen),sum(positive));
end
methods = {'split1','split2','released_grid','released_cal','basic', ...
           'no_rbf','features','full_zero','full','full_f1'};
if compareRelease, methods{end+1} = 'matched'; end
metrics = {'AUC','accuracy','macroF1','exactMatch'};
result = struct('methods',{methods},'metrics',{metrics},'seeds',seeds,'fraction',fraction);
result.scores = zeros(numel(seeds),numel(methods),numel(metrics));
fprintf('%s, %d rows, %d groups, %d tasks, %d views, training %.0f%%, cap %d\n', ...
    name,size(Y,1),G,size(Y,2),numel(X),100*fraction,nIter);
for k = 1:numel(seeds)
    rng(seeds(k),'twister');
    % Sort whole groups by random key, then preserve original row order.
    [~,order] = sort(rand(G,1));
    position = zeros(G,1);
    position(order) = (1:G).';
    [~,idx] = sortrows([position(g),(1:numel(g)).']);
    r = position(g(idx));
    edges = floor(G*[fraction .6 .8]);
    tr = idx(r <= edges(1));
    v = idx(r > edges(2) & r <= edges(3));
    t = idx(r > edges(3));
    result.split{k} = struct('train',tr,'validation',v,'test',t);
    options = struct('seed',seeds(k),'nIter',nIter);
    [m,report,c] = SPLIT_select(rows(X,tr),Y(tr,:),rows(X,v),Y(v,:),options);
    result.report{k} = report;
    c.full = m;
    if compareRelease
        options.solver = 'release';
        [c.matched,result.releaseReport{k}] = SPLIT_select( ...
            rows(X,tr),Y(tr,:),rows(X,v),Y(v,:),options);
    end
    Xt = rows(X,t);
    % Controls with different thresholds can share raw scores.
    scores = cell(1,numel(report));
    official = cell(1,numel(report));
    for j = 1:numel(methods)
        f = c.(methods{j});
        i = f.index;
        result.index(k,j) = i;
        if strcmp(methods{j},'matched')
            % The same grid index can now refer to different factors.
            report = result.releaseReport{k};
            scores{i} = [];
        end
        if isempty(scores{i})
            [~,scores{i}] = SPLIT_predict(f,Xt);
            if external, [~,official{i}] = SPLIT_predict(f,Xe); end
        end
        values = evaluate(Y(t,:),scores{i},f.threshold);
        result.scores(k,j,:) = values;
        fprintf('%s %d %-13s id %2d %-8s %s %.8f %.8f %.8f %.8f\n', ...
            name,seeds(k),methods{j},i,f.map.name,report(i).status,values);
        if external
            result.official(k,j,:) = evaluate(Ye,official{i},f.threshold);
            result.officialPositive(k,j,:) = evaluate(Ye(positive,:),official{i}(positive,:),f.threshold);
        end
    end
end
summarize('Held out',result.scores,methods);
if external
    summarize('Official Test',result.official,methods);
    summarize('Official Test with retained labels',result.officialPositive,methods);
end
end

function B = rows(X,idx)
B = cellfun(@(x) x(idx,:),X,'UniformOutput',false);
end

function values = evaluate(Y,S,threshold)
[a,c,d] = split_metrics(Y,S,threshold);
values = [a c d.macroF1 d.exactMatch];
end

function summarize(label,scores,methods)
fprintf('%s means: AUC, accuracy, macro F1, exact match\n',label);
for j = 1:numel(methods)
    fprintf('%-13s %.8f %.8f %.8f %.8f\n',methods{j},mean(scores(:,j,:),1));
end
end
