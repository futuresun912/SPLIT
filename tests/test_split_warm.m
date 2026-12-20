function test_split_warm()
%TEST_SPLIT_WARM Training-only subspace initialization for SPLIT1 and SPLIT2.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(fileparts(fileparts(mfilename('fullpath'))));
X = {repmat([1;0;0;-1],25,1),repmat([1;-1;1;-1],25,1)};
y = repmat([1;1;-1;-1],25,1);
D = [X{:}]/2;
ridge = (D'*D+eye(2))\(D'*y);
o = struct('lambda1',1,'lambda2',1,'eta',1,'numK',1,'flagB',true, ...
    'flagRho','line','nIter',3,'absTol',0,'balance',true);
for p = [1 2]
    o.flagA = p==2;
    o.initTheta = [];
    [base,s0] = SPLIT_train(X,{y},o);
    assert(strcmp(s0.initialization,'spectral') && base(2)==0);

    % The second view has zero marginal correlation. Joint ridge supplies
    % the missing direction even before the solver's stopping-time check.
    o.initTheta = ridge;
    [w,s] = SPLIT_train(X,{y},o);
    assert(strcmp(s.initialization,'warm') && all(sign(D*w)==y));
    assert(s.Fval(end)<s0.Fval(end) && all(diff(s.Fval)<=1e-10));
    f = .5*norm(D*w-y)^2 + sum(abs(s.A).^p)/p + (sum(s.B.^2)+s.H^2)/2;
    assert(abs(f-s.Fval(end))<1e-10);
    assert(norm(s.B.^2-abs(s.A).^p)<1e-10);

    % Sign and overall scale of the proxy leave the subspace invariant.
    o.initTheta = sparse(-4*ridge);
    assert(norm(SPLIT_train(X,{y},o)-w)<1e-10);
    checkSnapshots(X,y,o);

    % Fully sparse predictions and zero views should fall back exactly.
    for seed = {zeros(2,1),[1;0],[0;1]}
        o.initTheta = seed{1};
        [w,s] = SPLIT_train(X,{y},o);
        assert(strcmp(s.initialization,'fallback') && isequal(w,base));
    end
end
% Two tasks and a rank-deficient proxy. Batched and individual designs
% must give equal coefficients with a valid full-rank proxy.
o.numK = 2;
X2 = [X;X];
Y2 = {y;X{2}};
o.initTheta = [ridge ridge];
[~,s] = SPLIT_train(X2,Y2,o);
assert(strcmp(s.initialization,'fallback'));
o.initTheta = (D'*D+eye(2))\(D'*[Y2{:}]);
[w,s] = SPLIT_train(X2,Y2,o);
assert(strcmp(s.initialization,'warm'));
o.shared = true;
assert(norm(w-SPLIT_train(X2,Y2,o),'fro')<1e-9);

% A nonzero basis orthogonal to the signal gives an all-zero ridge H.
o.numK = 1;
o.initTheta = [0;1];
[~,s] = SPLIT_train({[D(:,1),zeros(size(y))]},{y},o);
assert(strcmp(s.initialization,'fallback'));
for seed = {ones(1,2),[NaN;0],[0;Inf],[1i;0]}
    o.initTheta = seed{1};
    reject(X,y,o,'SPLIT:WarmShape');
end
o.initTheta = ridge;
o.balance = false;
reject(X,y,o,'SPLIT:WarmMode');
o.balance = true;
o.flagRho = 'fix';
reject(X,y,o,'SPLIT:WarmMode');
disp('SPLIT warm-start checks passed.');
end

function checkSnapshots(X,y,o)
% A column of iteration numbers yields a row of accepted warm-start fits.
o.nIter = 8;
[w,base] = SPLIT_train(X,{y},o);
assert(~isfield(base,'checkpointTheta'));
o.checkpoints = [1;3;8];
[z,s] = SPLIT_train(X,{y},o);
assert(isequal(z,w) && isequal(s.Fval,base.Fval));
assert(isequal(s.checkpoints,[1 3 8]) && isequal(size(s.checkpointTheta),[1 3]));
checkPrefixes(X,y,o,s);
% A request to stop at an intermediate checkpoint takes effect immediately.
target = s.checkpointTheta{2};
o.stopFcn = @(theta,iter) iter==3 && isequal(theta,target);
[z,t] = SPLIT_train(X,{y},o);
assert(strcmp(t.status,'validation') && t.iterations==3 && isequal(z,target));
assert(isequal(t.Fval,base.Fval(1:3)) && isequal(t.checkpoints,[1 3]));
assert(isequal(t.checkpointTheta,s.checkpointTheta(1:2)));
% The cap takes priority even if the callback would otherwise stop.
o.stopFcn = @(theta,iter) iter==o.nIter;
[z,t] = SPLIT_train(X,{y},o);
assert(isequal(w,z) && isequal(t.Fval,base.Fval) && strcmp(t.status,'maxIter'));
for bad = {[],1,'true',@(theta,iter) 1,@(theta,iter) [true false]}
    o.stopFcn = bad{1};
    reject(X,y,o,'SPLIT:StopFcn');
end
o.stopFcn = @(theta,iter) true;
o.checkpoints = [];
reject(X,y,o,'SPLIT:StopFcn');
o = rmfield(o,'stopFcn');

% Locate the iteration that would stop without checking the inactive view.
o.initTheta = [];
o.nIter = 500;
o.absTol = 1e-5;
o.checkpoints = [];
o.revive = false;
[~,stopped] = SPLIT_train(X,{y},o);
assert(~isfield(stopped,'checkpoints'));
k = stopped.iterations;
o.revive = true;
[w,base] = SPLIT_train(X,{y},o);
assert(base.revivals==1 && base.iterations>k && base.iterations<o.nIter);
o.checkpoints = [1 k o.nIter];
[z,s] = SPLIT_train(X,{y},o);
assert(isequal(w,z) && isequal(s.Fval,base.Fval) && s.revivals==1);
assert(isequal(s.checkpoints,[1 k base.iterations]) && s.checkpointTheta{2}(2)~=0);
checkPrefixes(X,y,o,s);
o.stopFcn = @(theta,iter) iter==k && theta(2)~=0;
[z,t] = SPLIT_train(X,{y},o);
assert(t.revivals==1 && strcmp(t.status,'validation') && t.iterations==k);
assert(isequal(z,s.checkpointTheta{2}) && isequal(t.checkpoints,[1 k]));
% The normal stopping criterion also takes priority over the callback.
o.checkpoints = base.iterations;
o.stopFcn = @(theta,iter) true;
[z,t] = SPLIT_train(X,{y},o);
assert(isequal(w,z) && strcmp(t.status,'converged'));
o = rmfield(o,'stopFcn');

% Convergence before the first requested sample must still return the fit.
o.checkpoints = o.nIter;
[z,s] = SPLIT_train(X,{y},o);
assert(isequal(s.checkpoints,base.iterations) && isequal(s.checkpointTheta,{z}));
for bad = {0,-1,1.5,NaN,Inf,1i,501,[2 2],[4 3],ones(2),'3',{1}}
    o.checkpoints = bad{1};
    reject(X,y,o,'SPLIT:Checkpoints');
end
end

function checkPrefixes(X,y,o,s)
o = rmfield(o,'checkpoints');
for j = 1:numel(s.checkpoints)
    o.nIter = s.checkpoints(j);
    assert(isequal(SPLIT_train(X,{y},o),s.checkpointTheta{j}));
end
end

function reject(X,y,o,identifier)
try
    SPLIT_train(X,{y},o);
catch err
    assert(strcmp(err.identifier,identifier));
    return
end
error('Missing validation error %s.',identifier);
end
