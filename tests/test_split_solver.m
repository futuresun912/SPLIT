function test_split_solver()
%TEST_SPLIT Toolbox-free regression tests for training and prediction.
oldPath = path;
oldRng = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));

x = (1:40)';
views = @(i) {[sin(x(i)/3),mod(x(i),7)-3], ...
    [cos(x(i)/4),mod(5*x(i),13),0.1*ones(numel(i),1)]};
Y = 2*[sin(x/3)>.15,mod(x,7)>3,cos(x/4)<0,mod(5*x,13)>5]-1;
L = views(1:24);
X = repmat(L,4,1);
y = num2cell(Y(1:24,:),1).';
for squared = [false true]
    o = struct('flagA',squared,'flagB',true,'lambda1',.5,'lambda2',3, ...
        'eta',2,'numK',2,'nIter',5,'absTol',0,'flagRho','line','dbFlag',false);
    rng(17,'twister');
    [theta,s] = SPLIT_train(X,y,o);
    checkFit(X,y,theta,s,o);
    o.shared = true;
    rng(17,'twister');
    [w,a] = SPLIT_train(X,y,o);
    near(w,theta);
    near(a.Fval,s.Fval);
    o.balance = true;
    o.nIter = 25;
    [w,a] = SPLIT_train(X,y,o);
    checkFit(X,y,w,a,o);
    assert(all(diff(a.Fval) <= 1e-10*max(1,max(a.Fval))));
    checkFixed(X,y,o);
end
bad = X;
bad{2,1}(1,1) = 99;
failed = false;
try
    SPLIT_train(bad,y,o);
catch exception
    failed = strcmp(exception.identifier,'SPLIT:Shared');
end
assert(failed,'Shared training accepted different task matrices.');
checkPrediction(L,Y(1:24,:),views(25:36),Y(25:36,:),views(37:40));
disp('SPLIT regression tests passed.');
end

function checkFit(X,y,theta,s,o)
assert(s.iterations == o.nIter && numel(s.Fval) == o.nIter && strcmp(s.status,'maxIter'));
assert(isfinite(s.wallTime) && s.wallTime >= 0 && s.backtracks >= 0 && s.restarts >= 0);
% Equation (8) and the full objective, independently of the training code.
p = 1+o.flagA;
mass = abs(s.A).^p;
near(s.B.^2,(o.lambda1/o.lambda2)*[sum(mass(1:2,:),1);sum(mass(3:5,:),1)]);
near(s.W,s.A.*s.B([1 1 2 2 2],:));
near(theta,s.W*s.H);
f = o.lambda1*sum(mass(:))/p + o.lambda2*sum(s.B(:).^2)/2 + o.eta*sum(s.H(:).^2)/2;
[pred,raw] = SPLIT_test(X,theta,struct('flagRC',false));
for t = 1:numel(y)
    score = [X{t,:}]*theta(:,t)/2;
    near(raw{t},score);
    near(pred{t},score);
    f = f+sum((score-y{t}).^2)/2;
end
near(s.Fval(end),f);
end

function checkFixed(X,y,o)
% Recompute the first fixed step for tasks with different row counts.
o.shared = false;
o.balance = false;
o.flagRho = 'fix';
o.rho_A = .001;
o.nIter = 1;
rng(21,'twister');
A = rand(5,2);
H = rand(2,4);
g = zeros(size(A));
for t = 1:4
    X(t,:) = cellfun(@(v) v(t:end,:),X(t,:),'UniformOutput',false);
    y{t} = y{t}(t:end);
    D = [X{t,:}]/2;
    g = g+D'*(D*A*H(:,t)-y{t})*H(:,t)';
end
z = A-o.rho_A*(g+o.flagA*o.lambda1*A);
if ~o.flagA, z = sign(z).*max(0,abs(z)-o.rho_A*o.lambda1); end
rng(21,'twister');
[w,s] = SPLIT_train(X,y,o);
near(s.A,z);
checkFit(X,y,w,s,o);
for t = 1:4
    R = [X{t,:}]*s.W/2;
    near((R'*R+o.eta*eye(2))*s.H(:,t),R'*y{t});
end
o.rho = o.rho_A;
o = rmfield(o,'rho_A');
rng(21,'twister');
near(SPLIT_train(X,y,o),w);
end

function checkPrediction(L,Y,V,Yv,H)
% Ties receive half credit. A single-class task contributes no AUC.
[a,c,d] = split_metrics([[-1;1;-1;1],-ones(4,1)],[[0;0;-1;2],zeros(4,1)],[0 1]);
near([a c d.macroF1 d.microF1 d.exactMatch d.balancedAccuracy],[7/8 7/8 .4 .8 .75 .75]);
assert(isnan(d.taskAUC(2)));
% Transforming one row in isolation must use the same training parameters.
first = {H{1}(1,:),H{2}(1,:)};
for name = {'basic','bal','root','unit','rbf'}
    [Z,map] = split_map(L,name{1});
    entire = split_map(H,map);
    one = split_map(first,map);
    assert(all(isfinite([Z{1}(:);Z{2}(:)])));
    near([one{:}],[entire{1}(1,:),entire{2}(1,:)]);
end
opts = struct('seed',203,'nIter',5,'absTol',0);
state = rng;
[m,r,b] = SPLIT_select(L,Y,V,Yv,opts);
assert(isequaln(state,rng) && numel(r) == 12);
quality = [r.validationAUC]+[r.validationAccuracy];
[~,best] = max(quality);
assert(m.index == best && all(isfinite(quality)));
[labels,scores] = SPLIT_predict(m,V);
assert(isequal(labels,2*bsxfun(@ge,scores,m.threshold)-1));
[a,c] = split_metrics(Yv,scores,m.threshold);
near([a c],[r(best).validationAUC r(best).validationAccuracy]);
[~,~,d] = split_metrics(Yv,scores,b.full_f1.threshold);
[~,c0,uncal] = split_metrics(Yv,scores,0);
assert(d.macroF1 >= uncal.macroF1 && c >= c0-1e-12);
assert(all([r.revivals] == 0)); % Fixed iteration budget, no stopping check.
opts.revive = false;
opts.solver = 'release';
[~,reference] = SPLIT_select(L,Y,V,Yv,opts);
assert(numel(reference) == 12 && ~any(arrayfun(@(x) x.params.balance,reference)));
assert(~any(arrayfun(@(x) x.params.revive,reference)));
near([reference(1:4).validationAUC],[r(1:4).validationAUC]);
opts.solver = 'auto';
modes = {'classic','basic','no_rbf'};
limits = [4 6 9];
for j = 1:numel(modes)
    opts.mode = modes{j};
    n = limits(j);
    [model,report] = SPLIT_select(L,Y,V,Yv,opts);
    [~,best] = max(quality(1:n));
    assert(numel(report) == n && model.index == best);
end
opts.calibration = 'none';
uncut = SPLIT_select(L,Y,V,Yv,opts);
assert(uncut.index == best && all(uncut.threshold == 0));
opts.calibration = 'macroF1';
f1 = SPLIT_select(L,Y,V,Yv,opts);
assert(f1.index == best);
near(f1.threshold,r(best).f1Threshold);
end

function near(a,b)
assert(isequal(size(a),size(b)) && norm(a(:)-b(:)) <= 1e-9*max(1,norm(b(:))));
end
