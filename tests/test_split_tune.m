function test_split_tune(trials)
%TEST_SPLIT_TUNE Exercise validation, warm starts and optional Optuna search.
% Run without arguments for a toolbox-free test or pass 3 to test Python.
if nargin<1, trials = 0; end
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));

% Two aligned views and four tasks. Leave the last eight rows for prediction.
x = (1:60)';
views = @(i) {[sin(x(i)/3),mod(x(i),7)-3,sin(x(i)/11)], ...
              [cos(x(i)/4),mod(5*x(i),13),cos(x(i)/5)]};
labels = 2*double([sin(x/3)>0.15,mod(x,7)>3,cos(x/4)<0,mod(5*x,13)>5])-1;
L = views(1:28);
V = views(39:52);
Y = labels(1:28,:);
Yv = labels(39:52,:);
[~,~,controls] = SPLIT_select(L,Y,V,Yv,struct('nIter',15,'revive',false));
base = controls.features;
assert(base.params.balance);
opts = struct('trials',trials,'cap',15,'screen',4,'checkpoints',[2 4 8], ...
              'patience',2,'guard',false);
[model,r,fits] = SPLIT_tune(base,L,Y,V,Yv,opts);
assert(numel(r.screen)==3*trials && numel(r.final)==3+3*(trials>0));
assert(numel(fits)==numel(r.final));
spent = sum([r.final.steps]);
if ~isempty(r.screen)
    spent = spent+sum([r.screen.steps]);
    assert(all([r.screen.steps]<=opts.screen));
end
assert(r.totalSteps==spent);
for start = {'cold','ridge','lasso'}
    ids = find(strcmp({r.final.start},start{1}));
    assert(numel(ids)==1+(trials>0) && r.final(ids(1)).trial==0);
    if trials>0, assert(r.final(ids(2)).trial>0); end
end
for i = 1:numel(fits)
    f = fits{i};
    z = r.final(i);
    trace = z.trace;
    assert(all(diff([trace.iteration])>0) && trace(end).iteration==z.steps);
    assert(z.steps<=opts.cap && z.iteration<=z.steps);
    [value,best] = max([trace.score]);
    assert(z.score==value && z.iteration==trace(best).iteration);
    assert(isequal(z.threshold,trace(best).threshold));
    assert(f.iteration==z.iteration && strcmp(f.start,z.start));
    assert(isequal(f.map,base.map) && isequal(f.offset,base.offset));
    assert(~any(isfield(f,{'stopFcn','initTheta'})));
    assert(~any(isfield(f.params,{'stopFcn','initTheta'})));
    [~,scores] = SPLIT_predict(f,V);
    [auc,acc] = split_metrics(Yv,scores,f.threshold);
    assert(abs(auc-z.auc)<1e-12 && abs(acc-z.acc)<1e-12);
    assert(abs(auc+acc-z.score)<1e-12 && isequal(f.threshold,z.threshold));
end
[~,best] = max([r.final.score]);
assert(r.selected==best && isequal(model,fits{best}));
[p,s] = SPLIT_predict(model,views(53:60));
assert(isequal(size(p),[8 4]) && all(isfinite(s(:))));
assert(isequal(p,2*double(bsxfun(@ge,s,model.threshold))-1));

% Reconstruct the validation guard from the unguarded finalists.
opts.guard = true;
[~,g] = SPLIT_tune(base,L,Y,V,Yv,opts);
valid = find([r.final.auc]>=r.final(1).auc & [r.final.acc]>=r.final(1).acc);
[~,best] = max([r.final(valid).score]);
assert(g.selected==valid(best));

% A single start with no checkpoints scores only the terminal model.
% AUC is undefined for single-class tasks, so accuracy alone must decide.
opts.starts = {'ridge'};
opts.checkpoints = [];
opts.trials = 0;
singleClass = ones(size(Yv));
call = @(o) SPLIT_tune(base,L,Y,V,singleClass,o);
[one,only] = call(opts);
assert(numel(only.final)==1 && numel(only.final.trace)==1);
assert(isnan(only.final.auc) && only.final.score==only.final.acc);
assert(one.iteration==only.totalSteps && strcmp(one.start,'ridge'));
bad = opts;
bad.starts = {'cold','cold'};
expectFailure(@() call(bad),'tune:Starts');
bad = opts;
bad.checkpoints = [2 1];
expectFailure(@() call(bad),'tune:Checkpoints');
bad = opts;
bad.trials = 1;
expectFailure(@() call(bad),'tune:Trials');
expectFailure(@() SPLIT_tune(controls.split1,L,Y,V,Yv,opts),'SPLIT:Classic');
opts.starts = {'cold','ridge','lasso'};
opts.checkpoints = [2 4 8];

% Identical validation rows and balanced targets force every checkpoint
% to tie. Keep step 2, stop after the two unsuccessful checks at 4 and 8.
opts.trials = 0;
opts.guard = false;
V = {zeros(4,3),zeros(4,3)};
Yv = repmat([1;-1;1;-1],1,4);
[tied,t] = SPLIT_tune(base,L,Y,V,Yv,opts);
assert(t.selected==1 && tied.iteration==2 && all(tied.threshold==0));
assert(all([t.final.score]==1) && all([t.final.iteration]==2));
stopped = strcmp({t.final.status},'validation');
assert(any(stopped) && all([t.final(stopped).steps]==8));
opts.patience = 0;
[~,unlimited] = SPLIT_tune(base,L,Y,V,Yv,opts);
assert(~any(strcmp({unlimited.final.status},'validation')));
assert(unlimited.totalSteps>t.totalSteps);
disp('SPLIT tuning tests passed.');
end

function expectFailure(action,id)
try
    action();
catch err
    assert(strcmp(err.identifier,id));
    return
end
error('Expected error %s.',id);
end
