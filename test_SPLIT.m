function test_SPLIT(trials)
%TEST_SPLIT Run the numerical, demo preprocessing and evaluation checks.
% Pass 3 to exercise the optional Optuna bridge.
if nargin<1, trials = 0; end
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'tests'),fullfile(root,'utils'));
test_split_solver;
test_warm_proxy;
test_split_warm;
test_split_tune(trials);
test_split_balance;
test_numeric_inputs;
test_legacy_metrics;
check_SPLIT_claims(0);
checkSparse(trials);
end

function checkSparse(trials)
% Exercise masked inference and support guards on the actual checkpoints.
x = (1:64)';
views = @(i) {[sin(x(i)),cos(x(i))], [mod(x(i),7),x(i),ones(numel(i),1)]};
Yall = 2*double([sin(x)>0,cos(x)>0,mod(x,7)>3])-1;
L = views(1:30);
V = views(41:56);
Y = Yall(1:30,:);
Yv = Yall(41:56,:);
o = struct('cap',24,'starts',{{'cold','ridge','lasso'}},'checkpoints',[2 4 8 16], ...
    'trials',trials,'screen',3,'maxFeatures',1);
run = @(opts) SPLIT_sparse(L,Y,V,Yv,opts);
[m,r,ref] = run(o);
base = r.final(1);
best = r.final(r.selected);
assert(r.options.maxFeatures==1 && r.options.guard && r.options.preserveFactors);
assert(best.eligible && best.active<=base.active && base.active<=1);
assert(all(best.counts<=base.counts) && best.auc>=base.auc && best.acc>=base.acc);
assert(r.final(2).reusedSteps==r.final(2).steps);
assert(isequal(ref.columns,cellfun(@(k) sort(k),ref.columns,'UniformOutput',false)));
assert(numel(r.screen)==3*trials);
steps = sum([r.final.steps]-[r.final.reusedSteps]);
if ~isempty(r.screen), steps = steps+sum([r.screen.steps]); end
assert(steps==r.totalSteps);
for candidate = r.final
    for h = candidate.trace
        allowed = all(h.counts<=base.counts) && h.acc>=base.acc && h.auc>=base.auc;
        assert(h.active<=1 && h.eligible==allowed);
        assert(~h.eligible || h.score<=best.score);
    end
end
[~,s] = SPLIT_predict(m,V);
[auc,acc] = split_metrics(Yv,s,m.threshold);
assert(auc==best.auc && acc==best.acc);
assert(sum(cellfun(@numel,m.columns))==best.active);
X = views(57:64);
small = cellfun(@(v,c) v(:,c),X,m.columns,'UniformOutput',false);
[y,s] = SPLIT_predict(m,X);
[ys,ss] = SPLIT_predict(m,small,'selected');
assert(isequal(y,ys) && isequal(s,ss));
for j = 1:numel(X)
    X{j}(:,setdiff(1:size(X{j},2),m.columns{j})) = -100;
end
[~,changed] = SPLIT_predict(m,X);
assert(isequal(changed,s));
bad = o;
for n = {0,6,-1,1.25,Inf,[],[2 3]}
    bad.maxFeatures = n{1};
    mustFail(@() run(bad));
end
mustFail(@() SPLIT_select(L,Y,V,Yv,o));
mustFail(@() SPLIT_predict(m,small,'guess'));
mustFail(@() SPLIT_predict(m,X,'selected'));
badBase = rmfield(ref,'columns');
badBase.map.name = 'unit';
mustFail(@() SPLIT_tune(badBase,L,Y,V,Yv,o));
% No variable features. A zero-column model must retain its intercepts.
L = {ones(30,2),ones(30,3)};
V = {ones(16,2),ones(16,3)};
o = struct('cap',5,'maxFeatures',2,'checkpoints',[]);
[z,r] = SPLIT_sparse(L,Y,V,Yv,o);
assert(r.maxFeatures==0 && all(cellfun(@isempty,z.columns)));
[~,s] = SPLIT_predict(z,V);
[~,ss] = SPLIT_predict(z,{zeros(16,0),zeros(16,0)},'selected');
assert(isequal(s,ss));
disp('SPLIT feature limits and compact inference passed.');
end

function mustFail(action)
try
    action();
catch
    return
end
error('test:ExpectedError','Invalid input was accepted.');
end
